"""Explicit, resumable 1M capacity continuation after acoustic-KD checks failed.

The default action performs CPU checks only. ``--action pilot`` first requires a
passing CPU preflight, then makes one GPU call. Evaluation is a separate action.
Each GPU allocation requires a fresh caller-provided allocation token. Exact
training state resumes, while retries cannot silently buy another allocation.
"""
import json
import os
from pathlib import Path
import re
import threading
import time

import modal


HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/indra_ctc_1m_fit_v2')
app = modal.App('sapc2-indra-ctc-1m-fit-v2')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}
# Volume snapshots alone cannot exclude two separately launched apps. This
# atomic CPU claim prevents concurrent purchases and persists after failures.
claims = modal.Dict.from_name('sapc2-indra-ctc-1m-fit-v2-claims', create_if_missing=True)
ACTIVE_KEY = '__active_allocation__'

# Keep dependency recipes explicit so Modal reconstructs the same app remotely.
# Complete package installation and SCTK compilation before source mounts.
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
    image = image.add_local_file(
        HERE / 'artifacts/compact_ctc/frozen_sources/main/pretrained_ctc_worker.py',
        '/app/baseline_main_pretrained_ctc_worker.py')
    for name in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py',
                 'pretrained_ctc_worker.py', 'pretrained_ctc_stream.py', 'indra_ctc.py',
                 'indra_ctc_worker.py', 'indra_ctc_feature_kd.py',
                 'modal_indra_ctc_feature_kd.py'):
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
    .env({'CUDA_VISIBLE_DEVICES': '', 'OPENBLAS_NUM_THREADS': '1',
          'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}))
score_image = (add_worker_sources(score_image)
    .add_local_file(HERE / 'SAPC-template/track2_starting_kit/local_decode.py',
                    '/app/track2_decode.py'))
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


@app.function(image=preflight_image, cpu=(4, 4), memory=(16384, 16384), timeout=300,
              volumes=volumes, max_containers=1, retries=0)
def preflight(allocation: str = ''):
    from indra_ctc_feature_kd import preflight as run
    if allocation and (re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', allocation) is None or claims.get(allocation) is not None):
        raise RuntimeError('Use a fresh explicit allocation token; prior allocations cannot be retried')
    if allocation and claims.get(ACTIVE_KEY) is not None:
        raise RuntimeError('Another 1M allocation is active; only its owner can release the branch lock')
    runs.reload()
    result = run(runs.commit)
    if allocation:
        claim = {'allocation': allocation, 'config_sha256': result['config_sha256'],
                 'reserved_unix': time.time(), 'deadline_unix': time.time() + 3600,
                 'automatic_retry': False}
        if not claims.put(ACTIVE_KEY, claim, skip_if_exists=True):
            raise RuntimeError('Another app acquired the 1M branch lock; no GPU has been allocated')
        try:
            if not claims.put(allocation, claim, skip_if_exists=True):
                raise RuntimeError('Another app already claimed this explicit allocation')
        except Exception:
            if (claims.get(ACTIVE_KEY) or {}).get('allocation') == allocation:
                claims.pop(ACTIVE_KEY)
            raise
    return result


@app.function(image=preflight_image, cpu=(4, 4), memory=(16384, 16384), timeout=600,
              volumes=volumes, max_containers=1, retries=0)
def probe():
    from indra_ctc_feature_kd import probe as run
    runs.reload()
    return run(runs.commit)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152), timeout=3600,
              scaledown_window=5, volumes=volumes, max_containers=1, retries=0)
def pilot(allocation: str):
    started = time.monotonic()
    claim = claims.get(allocation)
    if claim is None or (claims.get(ACTIVE_KEY) or {}).get('allocation') != allocation:
        raise RuntimeError('Explicit CPU preflight reservation is required before the pilot')
    watchdog = threading.Timer(max(.01, claim['deadline_unix'] - time.time() - 3), lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        if time.time() >= claim['deadline_unix']:
            raise RuntimeError('The original allocation deadline has expired before imports')
        from indra_ctc_feature_kd import fit
        runs.reload()
        return fit(runs.commit, started=started, allocation=allocation, deadline_unix=claim['deadline_unix'])
    finally:
        watchdog.cancel()
        if (claims.get(ACTIVE_KEY) or {}).get('allocation') == allocation:
            claims.pop(ACTIVE_KEY)


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=60, max_containers=1, retries=0)
def release_expired(allocation: str):
    """Explicit repair after a hard kill; never extend or retry an allocation."""
    active = claims.get(ACTIVE_KEY)
    if active is None:
        return {'released': False, 'reason': 'No active branch lock'}
    if not allocation or active.get('allocation') != allocation:
        raise RuntimeError('Only the exact active allocation owner can release its lock')
    # A killed interpreter may not execute finally. The original absolute
    # deadline plus a cushion ensures its GPU watchdog/function cap has elapsed.
    if time.time() <= active['deadline_unix'] + 60:
        raise RuntimeError('Allocation deadline plus 60 seconds has not elapsed; lock remains active')
    if claims.get(ACTIVE_KEY) != active:
        raise RuntimeError('Active allocation identity changed; refusing lock release')
    if not claims.put('__expired_release__:' + allocation, {'released_unix': time.time()}, skip_if_exists=True):
        raise RuntimeError('An explicit expired-lock release was already attempted for this owner')
    claims.pop(ACTIVE_KEY)
    return {'released': True, 'allocation': allocation, 'deadline_unix': active['deadline_unix'],
            'automatic_retry': False, 'next_training_requires_fresh_allocation_token': True}


@app.function(image=score_image, cpu=(4, 4), memory=(16384, 16384), timeout=7200,
              volumes=volumes, max_containers=1, retries=0)
def evaluate():
    from indra_ctc_feature_kd import evaluate_branch
    runs.reload()
    return evaluate_branch(runs.commit)


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=60, volumes={'/runs': runs}, max_containers=1, retries=0)
def status(allocation: str = ''):
    runs.reload()
    reports = {}
    for filename in ('preflight.json', 'preflight/report.json', 'config.json',
                     'pilot.json', 'promotion.json', 'training/config.json',
                     'training/progress.json', 'training/report.json',
                     'training/export.json', 'evaluation/report.json'):
        path = ROOT / filename
        if path.is_file():
            reports[filename] = json.loads(path.read_text())
    return {'root': str(ROOT), 'exists': ROOT.exists(), 'reports': reports,
            'claim': claims.get(allocation) if allocation else None,
            'active_allocation': claims.get(ACTIVE_KEY),
            'gpu_allocated': False}


@app.local_entrypoint()
def main(action: str = 'preflight', allocation: str = ''):
    if action not in ('preflight', 'probe', 'pilot', 'train', 'evaluate', 'status', 'release-expired'):
        raise ValueError('Choose preflight, probe, train, evaluate, status or release-expired')
    if action in ('pilot', 'train'):
        if not allocation:
            raise ValueError('Training requires --allocation with a fresh explicit budgeted token')
        checked = preflight.remote(allocation=allocation)
        config_sha = checked.get('config_sha256') if isinstance(checked, dict) else None
        if (not isinstance(checked, dict) or checked.get('passed') is not True
                or not isinstance(config_sha, str)
                or re.fullmatch(r'[0-9a-f]{64}', config_sha) is None):
            raise RuntimeError('CPU preflight must pass and return a valid config_sha256 before GPU allocation')
        result = {'preflight': checked, 'training': pilot.remote(allocation=allocation)}
    elif action == 'status':
        result = status.remote(allocation=allocation)
    elif action == 'release-expired':
        result = release_expired.remote(allocation=allocation)
    else:
        result = {'preflight': preflight, 'probe': probe, 'evaluate': evaluate, 'status': status}[action].remote()
    out = HERE / 'artifacts/compact_ctc/indra_ctc_1m_fit_v2'
    out.mkdir(parents=True, exist_ok=True)
    (out / (action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
