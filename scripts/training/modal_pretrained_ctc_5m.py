"""Explicit, bounded native FastConformer compression branch.

The default action performs CPU preflight only. ``--action train`` reserves one
training attempt during CPU preflight and then makes exactly one GPU call.
Evaluation is a separate CPU action. This app has no controller or continuation.
"""
import json
from pathlib import Path
import re
import time
import uuid

import modal


HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
VARIANT_SECONDS = {'5m': 7200, '2m': 7200}
app = modal.App('sapc2-pretrained-ctc-5m-v1')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}
# Claims survive app restarts. The CPU reservation excludes independent launches
# before either can purchase a GPU; the second key also rejects reused claims.
claims = modal.Dict.from_name('sapc2-native-compression-v2-claims', create_if_missing=True)


# Keep dependency recipes explicit so importing this launcher never reconstructs
# another app. Package installation and SCTK compilation precede source mounts.
base_image = (modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'sox', 'git', 'build-essential')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0', 'numpy==2.2.6',
                    'transformers==4.57.6', 'protobuf==5.29.5',
                    'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app:/app/SAPC-template/utils',
          'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
          'OMP_NUM_THREADS': '4'}))


def add_worker_sources(image):
    image = image.add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    # The completed teacher was trained with this frozen worker. The current
    # worker remains separately mounted for its cache and loss helpers.
    image = image.add_local_file(
        HERE / 'artifacts/compact_ctc/frozen_sources/main/pretrained_ctc_worker.py',
        '/app/baseline_main_pretrained_ctc_worker.py')
    for name in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py',
                 'pretrained_ctc_worker.py', 'pretrained_ctc_stream.py',
                 'pretrained_ctc_5m_worker.py', 'modal_pretrained_ctc_5m.py'):
        image = image.add_local_file(HERE / 'scripts/training' / name, '/app/' + name)
    return image.add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py',
                                '/app/glm_asr_nano_dev_worker.py')


image = add_worker_sources(base_image)
preflight_image = add_worker_sources(base_image.env({'CUDA_VISIBLE_DEVICES': ''}))
score_image = (base_image
    .uv_pip_install('onnxruntime==1.23.2', 'sentencepiece==0.2.1', 'threadpoolctl==3.6.0')
    .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                  'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                  'make -C /opt/SCTK config > /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK -j4 all >> /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK install >> /tmp/sctk.log 2>&1')
    .env({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
          'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
          'NUMEXPR_NUM_THREADS': '1'}))
score_image = (add_worker_sources(score_image)
    .add_local_file(HERE / 'SAPC-template/track2_starting_kit/local_decode.py',
                    '/app/track2_decode.py'))
# Preserve every source used by modal_ctc_cpu_finalize, plus this branch's
# worker, launcher, and frozen baseline alias above.
for name in ('indra_ctc.py', 'indra_ctc_worker.py'):
    score_image = score_image.add_local_file(HERE / 'scripts/training' / name, '/app/' + name)
for name in ('pretrained_ctc_cpu_worker.py', 'pretrained_ctc_cpu_optimize.py',
             'indra_ctc_cpu_worker.py', 'pretrained_ctc_onnx.py',
             'ctc_full_dev_cpu_worker.py', 'ctc_cpu_package_finalize.py'):
    score_image = score_image.add_local_file(HERE / 'scripts/evaluation' / name, '/app/' + name)
for filename, target in (
    ('submissions/track2/pretrained_ctc/model.py', 'pretrained_submission_model.py'),
    ('submissions/track2/pretrained_ctc/onnx_model.py', 'pretrained_onnx_model.py'),
    ('submissions/track2/pretrained_ctc/setup.sh', 'pretrained_setup.sh'),
    ('submissions/track2/pretrained_ctc/README.md', 'pretrained_README.md'),
    ('submissions/track2/compact_ctc/indra_model.py', 'indra_submission_model.py'),
):
    score_image = score_image.add_local_file(HERE / filename, '/app/' + target)


def require_preflight(result):
    config_sha = result.get('config_sha256') if isinstance(result, dict) else None
    if (not isinstance(result, dict) or result.get('passed') is not True
            or not isinstance(config_sha, str)
            or re.fullmatch(r'[0-9a-f]{64}', config_sha) is None):
        raise RuntimeError('CPU preflight must pass and return a valid config_sha256 before GPU allocation')
    return config_sha


def require_cpu():
    import os
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
        raise RuntimeError('Compression preflight and evaluation require CPU-only execution')


def branch_root(variant):
    if variant not in VARIANT_SECONDS:
        raise ValueError('Choose variant 2m or 5m')
    return BASE / f'pretrained_ctc_{variant}_v1'


@app.function(image=preflight_image, cpu=(4, 4), memory=(16384, 16384), timeout=300,
              volumes=volumes, max_containers=1, retries=0)
def preflight(variant: str = '5m', reserve: bool = False, resume: bool = False,
              allocation_id: str = ''):
    require_cpu()
    root = branch_root(variant)
    from pretrained_ctc_5m_worker import preflight as run
    runs.reload()
    result = run(runs.commit, variant=variant, resume=resume)
    config_sha = require_preflight(result)
    if reserve:
        if re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', allocation_id) is None:
            raise ValueError('An explicit allocation identifier is required')
        active_key = f'{variant}:active'
        previous = claims.get(active_key)
        if previous is not None and previous['deadline_unix'] <= time.time():
            claims.pop(active_key, None)
            previous = None
        if previous is not None:
            raise RuntimeError('This native variant already has an active GPU reservation')
        reserved_unix = time.time()
        claim = {'config_sha256': config_sha, 'reserved_unix': reserved_unix,
                 'deadline_unix': reserved_unix + VARIANT_SECONDS[variant],
                 'gpu_seconds': VARIANT_SECONDS[variant], 'automatic_retry': False,
                 'root': str(root), 'variant': variant, 'resume': resume,
                 'allocation_id': allocation_id}
        if not claims.put(f'{variant}:{allocation_id}:reserved', claim, skip_if_exists=True):
            raise RuntimeError('This immutable allocation identifier was already reserved')
        if not claims.put(active_key, claim, skip_if_exists=True):
            raise RuntimeError('Another app concurrently reserved this native variant')
    return result


def run_training(variant, allocation_id, resume, started):
    branch_root(variant)
    key = f'{variant}:{allocation_id}'
    claim = claims.get(key + ':reserved')
    if claim is None or claim['resume'] != resume:
        raise RuntimeError('Matching explicit CPU reservation is required before training')
    active = claims.get(f'{variant}:active')
    if active is None or active['allocation_id'] != allocation_id:
        raise RuntimeError('GPU allocation does not own the active variant reservation')
    if time.time() >= claim['deadline_unix']:
        raise RuntimeError('This immutable allocation deadline expired; it cannot be extended')
    if not claims.put(key + ':started', {'config_sha256': claim['config_sha256'],
            'started_unix': time.time(), 'deadline_unix': claim['deadline_unix']}, skip_if_exists=True):
        raise RuntimeError('This allocation already started; automatic retries are forbidden')
    try:
        from pretrained_ctc_5m_worker import fit
        runs.reload()
        result = fit(runs.commit, started=started, deadline_unix=claim['deadline_unix'],
                     variant=variant, allocation_id=allocation_id, resume=resume)
        claims.put(key + ':finished', {'unix': time.time(), 'result_step': result['updates_completed']})
        return result
    finally:
        current = claims.get(f'{variant}:active')
        if current is not None and current['allocation_id'] == allocation_id:
            claims.pop(f'{variant}:active', None)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152), timeout=7200,
              scaledown_window=5, volumes=volumes, max_containers=1, retries=0)
def train_5m(allocation_id: str, resume: bool = False):
    started = time.monotonic()
    return run_training('5m', allocation_id, resume, started)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152), timeout=7200,
              scaledown_window=5, volumes=volumes, max_containers=1, retries=0)
def train_2m(allocation_id: str, resume: bool = False):
    started = time.monotonic()
    return run_training('2m', allocation_id, resume, started)


@app.function(image=score_image, cpu=(4, 4), memory=(16384, 16384), timeout=7200,
              volumes=volumes, max_containers=1, retries=0)
def evaluate(variant: str = '5m'):
    require_cpu()
    from pretrained_ctc_5m_worker import evaluate_branch
    branch_root(variant)
    runs.reload()
    return evaluate_branch(runs.commit, variant=variant)


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=60, volumes={'/runs': runs}, max_containers=1, retries=0)
def status(variant: str = '5m'):
    runs.reload()
    root = branch_root(variant)
    reports = {}
    for filename in ('preflight.json', 'training/config.json', 'training/progress.json',
                     'training/best.json', 'training/export.json', 'training/latest.json',
                     'cpu_optimized/report.json'):
        path = root / filename
        if path.is_file():
            reports[filename] = json.loads(path.read_text())
    return {'root': str(root), 'exists': root.exists(), 'reports': reports,
            'active_allocation': claims.get(f'{variant}:active'), 'gpu_allocated_by_status': False}


@app.local_entrypoint()
def main(action: str = 'preflight', variant: str = '5m'):
    branch_root(variant)
    if action not in ('preflight', 'train', 'resume', 'evaluate', 'status'):
        raise ValueError('Choose preflight, train, resume, evaluate or status')
    if action in ('train', 'resume'):
        allocation_id = uuid.uuid4().hex
        resume = action == 'resume'
        checked = preflight.remote(variant=variant, reserve=True, resume=resume,
                                   allocation_id=allocation_id)
        require_preflight(checked)
        train = train_5m if variant == '5m' else train_2m
        result = {'preflight': checked, 'allocation_id': allocation_id,
                  'training': train.remote(allocation_id=allocation_id, resume=resume)}
    else:
        result = {'preflight': preflight, 'evaluate': evaluate, 'status': status}[action].remote(variant=variant)
    out = HERE / 'artifacts/compact_ctc' / f'pretrained_ctc_{variant}_v1'
    out.mkdir(parents=True, exist_ok=True)
    (out / (action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
