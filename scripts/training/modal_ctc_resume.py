"""One guarded, bounded continuation of each externally stopped CTC run.

The CPU precheck reads checkpoint state on Modal. It never exports weights or
changes the saved identity. The final remote invocation is the training GPU;
there is no parent controller, benchmark, or teacher-generation pass.
"""
import hashlib
import json
from pathlib import Path

import modal


HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
FROZEN = HERE / 'artifacts/compact_ctc/frozen_sources'
EXPERIMENT = Path('/runs/experiments/compact_ctc_20261016_v1')
CONTINUATION = 'external_stop_resume_20261018_v1'
# fit() starts its own timer after loading the shared feature cache and model.
# Reserve that startup time before passing its remaining numeric train budget.
STARTUP_RESERVE_SECONDS = 300
EXPORT_RESERVE_SECONDS = 180
MAIN_WORKER = '60b59e6c0323eaa4c59b99af043c0ab9527a023e97fc8a1b6871a5b7dbd87a56'
SMALL_WORKER = 'c132febd38f2985efe5d9f30b82805e9d2b102ac7e54e8466c096fc369a75aca'
SMALL_SHARED = '15089dd87826280574ed7f831c169e156a3f0a9db45396c8f2bed0972e3d6136'
SMALL_MODEL = '31af91695b4457cb12a7f42b662ce66bae137a179090cef6d2fa8564f06cb0c0'
COMMON_SOURCES = {
    'compact_ctc.py': '8574dfc486571b077d40bb5ba2a0413cbb718cba32edff784496f1288da191bc',
    'compact_ctc_worker.py': '7b1428e11e77dacf289f3f8c8d07acf3127772ebd34d97bb617fac7754f24ffb',
    'moonshine_refinement_utils.py': '3aef139bfcc5cc286bcb405c652e9e3d0448d174fa4ade50d02ceb4eb9173f9d',
    'glm_asr_nano_dev_worker.py': '330d253a3f0dceeec29c6b6f3cae892496667faa0765f83838e0fcd9b66dea81',
}
SPECS = {
    'main': {'folder': 'pretrained_medium', 'step': 11900, 'max_updates': 14256,
             'gpu_hard_seconds': 3000, 'gpu_soft_seconds': 1800},
    'small': {'folder': 'indra_ctc_1m', 'step': 42500, 'max_updates': 61888,
              'gpu_hard_seconds': 2700, 'gpu_soft_seconds': 1800},
}
app = modal.App('sapc2-ctc-guarded-continuation')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}
# Atomic skip-if-exists also prevents two separately launched apps from claiming
# the same continuation before their Volume snapshots become visible.
claims = modal.Dict.from_name('sapc2-ctc-continuation-claims', create_if_missing=True)

base_image = (modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'sox', 'git', 'build-essential')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0', 'numpy==2.2.6',
                    'transformers==4.57.6', 'protobuf==5.29.5', 'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app:/app/SAPC-template/utils',
          'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
common_image = base_image.add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
for filename in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py'):
    common_image = common_image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
common_image = common_image.add_local_file(
    HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
main_image = common_image.add_local_file(
    FROZEN / 'main/pretrained_ctc_worker.py', '/app/pretrained_ctc_worker.py')
small_image = common_image
for filename in ('pretrained_ctc_worker.py', 'indra_ctc_worker.py', 'indra_ctc.py'):
    small_image = small_image.add_local_file(FROZEN / 'small' / filename, '/app/' + filename)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    pending = path.with_suffix(path.suffix + '.next')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def _sources(kind):
    expected = {**COMMON_SOURCES, 'pretrained_ctc_worker.py': MAIN_WORKER if kind == 'main' else SMALL_SHARED}
    if kind == 'small':
        expected.update({'indra_ctc_worker.py': SMALL_WORKER, 'indra_ctc.py': SMALL_MODEL})
    for filename, digest in expected.items():
        if _sha(Path('/app') / filename) != digest:
            raise ValueError(f'Frozen {kind} source differs: {filename}')
    return expected


def _precheck(kind, reserve):
    import io
    import time
    import uuid

    import torch
    from normalize_hyp import normalize_text
    import glm_asr_nano_dev_worker as official

    runs.reload()
    spec = SPECS[kind]
    root = EXPERIMENT / spec['folder']
    folder = root / 'training'
    marker = root / 'continuations' / (CONTINUATION + '.json')
    if marker.exists():
        raise RuntimeError(f'{kind} continuation already claimed; inspect {marker}')
    sources = _sources(kind)
    config = json.loads((folder / 'config.json').read_text())
    progress = json.loads((folder / 'progress.json').read_text())
    # Loading and hashing happen only on Modal CPU. No checkpoint leaves Volume.
    checkpoint_bytes = (folder / 'recovery.pt').read_bytes()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    saved = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=False)
    del checkpoint_bytes
    if saved['identity'] != config:
        raise ValueError('Checkpoint and saved recipe identities differ')
    for key in ('model', 'optimizer', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'epoch', 'cursor', 'best'):
        if key not in saved:
            raise ValueError(f'Missing recovery state: {key}')
    if not saved['model'] or not saved['optimizer']['state'] or not saved['optimizer']['param_groups']:
        raise ValueError('Recovery has no model/optimizer state')
    if saved['step'] != spec['step'] or progress['step'] != saved['step']:
        raise ValueError(f'Expected inspected {kind} recovery at step {spec["step"]}')
    if progress['max_updates'] != spec['max_updates'] or progress.get('training_complete'):
        raise ValueError('Training plan differs or has already completed')
    if (saved['epoch'], saved['cursor']) != (progress['epoch'], progress['cursor']):
        raise ValueError('Progress and recovery cursors differ')
    if config['worker_sha256'] != sources['pretrained_ctc_worker.py' if kind == 'main' else 'indra_ctc_worker.py']:
        raise ValueError('Saved worker identity differs from mounted source')
    base = EXPERIMENT / 'pretrained_medium'
    audit = root / 'data/audit.json'
    audit_key = 'data_audit_sha256' if kind == 'main' else 'audit_sha256'
    if _sha(audit) != config[audit_key]:
        raise ValueError('Audited data identity differs')
    audit_data = json.loads(audit.read_text())
    if kind == 'main':
        if _sha(base / 'base_ctc.nemo') != config['base_sha256']:
            raise ValueError('Pretrained base differs')
        if _sha(base / 'data/teacher/targets_report.json') != config['teacher_report_sha256']:
            raise ValueError('Teacher report differs')
        for split in ('train', 'validation'):
            if _sha(base / f'data/{split}.jsonl') != audit_data['splits'][split]['sha256']:
                raise ValueError(f'Audited {split} manifest differs')
    else:
        if config['shared_worker_sha256'] != SMALL_SHARED or config['model_sha256'] != SMALL_MODEL:
            raise ValueError('Saved small-model/helper identity differs')
        if _sha(root / 'data/train.jsonl') != audit_data['train_sha256']:
            raise ValueError('Audited character manifest differs')
        if _sha(base / 'data/teacher/targets_report.json') != audit_data['teacher_report_sha256']:
            raise ValueError('Audited small-model teacher report differs')
        if _sha(base / 'features_batched/complete.json') != config['feature_manifest_sha256']:
            raise ValueError('Shared feature manifest differs')
    teacher = json.loads((base / 'data/teacher/targets_report.json').read_text())
    if (_sha(base / 'data/teacher/targets.jsonl') != teacher['targets_sha256']
            or _sha(base / 'data/train.jsonl') != teacher['train_sha256']):
        raise ValueError('Shared teacher targets/training manifest differ')
    benchmark = json.loads((root / 'gpu_benchmark.json').read_text())
    if benchmark['selected'] != config['policy']:
        raise ValueError('Saved batch policy differs')
    feature_report = json.loads((base / 'features_batched/complete.json').read_text())
    if feature_report['identity']['train_sha256'] != teacher['train_sha256']:
        raise ValueError('Feature cache refers to another training manifest')
    benchmark_feature_key = 'feature_cache_sha256' if kind == 'main' else 'feature_manifest_sha256'
    if _sha(base / 'features_batched/complete.json') != benchmark[benchmark_feature_key]:
        raise ValueError('Benchmark feature manifest differs')
    best = json.loads((folder / 'best.json').read_text())
    if _sha(folder / 'best.pt') != best['weights_sha256']:
        raise ValueError('Previously selected best checkpoint differs')
    # Exercise the import and official manifest path that failed in the first run.
    normalize_text('Continuation validation.')
    official.manifest_rows(16)
    hourly = 1.9512 + 8 * .04716 + 48 * .007992
    report = {'kind': kind, 'continuation': CONTINUATION, 'claim': str(uuid.uuid4()),
              'phase': 'prechecked', 'created_unix': time.time(), 'prior_progress': progress,
              'prior_best': best, 'config_sha256': _sha(folder / 'config.json'),
              'recovery_sha256': checkpoint_sha, 'identity': config, 'source_sha256': sources,
              'gpu': 'L40S', 'physical_cpu_cores': 8, 'memory_gib': 48,
              'gpu_hard_seconds': spec['gpu_hard_seconds'], 'gpu_soft_seconds': spec['gpu_soft_seconds'],
              'gpu_allocation_ceiling_estimate_usd': hourly * spec['gpu_hard_seconds'] / 3600,
              'cpu_precheck_ceiling_estimate_usd': (2 * .04716 + 4 * .007992) / 6,
              'cost_note': 'Published-rate time/resource bound, not an invoice; prior experiment spending is separate.',
              'state_policy': 'Unchanged fit restores model, optimizer, RNG and cursor; no benchmark, teacher pass or identity rewrite.'}
    if reserve:
        key = CONTINUATION + ':' + kind
        if not claims.put(key, report['claim'], skip_if_exists=True):
            raise RuntimeError(f'Atomic {kind} continuation claim already exists; no GPU launched')
        report['phase'] = 'claimed'
        marker.parent.mkdir(exist_ok=True)
        snapshot = marker.parent / (CONTINUATION + '_sources')
        snapshot.mkdir(exist_ok=False)
        import shutil
        for filename in sources:
            shutil.copy2(Path('/app') / filename, snapshot / filename)
        shutil.copy2(folder / 'config.json', snapshot / 'prior_config.json')
        _write(snapshot / 'prior_progress.json', progress)
        _write(marker, report)
        runs.commit()
    return report


@app.function(image=main_image, cpu=(2, 2), memory=(4096, 4096), timeout=600,
              volumes=volumes, max_containers=1)
def precheck_main(reserve: bool = False):
    return _precheck('main', reserve)


@app.function(image=small_image, cpu=(2, 2), memory=(4096, 4096), timeout=600,
              volumes=volumes, max_containers=1)
def precheck_small(reserve: bool = False):
    return _precheck('small', reserve)


def _train(kind, claim):
    import os
    import threading
    import time

    entered = time.time()
    runs.reload()
    spec = SPECS[kind]
    root = EXPERIMENT / spec['folder']
    marker = root / 'continuations' / (CONTINUATION + '.json')
    state = json.loads(marker.read_text())
    if state['claim'] != claim or state['phase'] not in ('claimed', 'gpu_training'):
        raise RuntimeError('Continuation claim missing, reused or terminal')
    initial = state['phase'] == 'claimed'
    if initial:
        if 'gpu_started_unix' in state:
            raise RuntimeError('Claimed continuation already has a GPU start time')
        state.update({'gpu_started_unix': entered,
                      'gpu_hard_deadline_unix': entered + spec['gpu_hard_seconds'],
                      'gpu_soft_deadline_unix': entered + spec['gpu_soft_seconds'],
                      'attempts': []})
    else:
        # The same Modal input may be restarted after preemption. Its original
        # budget stays fixed even if the last committed checkpoint is newer.
        for name, seconds in (('gpu_hard_deadline_unix', spec['gpu_hard_seconds']),
                              ('gpu_soft_deadline_unix', spec['gpu_soft_seconds'])):
            if abs(state[name] - state['gpu_started_unix'] - seconds) > .001:
                raise ValueError('Continuation deadline differs from original allocation')
    hard_deadline = state['gpu_hard_deadline_unix']
    soft_deadline = state['gpu_soft_deadline_unix']
    if time.time() >= hard_deadline:
        state.update({'phase': 'budget_exhausted', 'finished_unix': time.time(),
                      'error': 'Original GPU hard deadline expired before retry'})
        _write(marker, state)
        runs.commit()
        raise TimeoutError('Original continuation GPU deadline expired')
    attempt = {'number': len(state['attempts']) + 1, 'entered_unix': entered,
               'function_call_id': modal.current_function_call_id(),
               'input_id': modal.current_input_id(), 'initial': initial,
               'phase': 'startup'}
    state['attempts'].append(attempt)
    state['phase'] = 'gpu_training'
    _write(marker, state)
    runs.commit()
    # A per-input Modal timeout would restart on a retried input. This independent
    # process watchdog retains the first attempt's wall deadline, including all
    # cache loading, validation, training and export work on the GPU allocation.
    watchdog = threading.Timer(max(0., hard_deadline - time.time()), lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        _sources(kind)
        if _sha(root / 'training/config.json') != state['config_sha256']:
            raise ValueError('Training recipe changed after CPU precheck')
        if initial and _sha(root / 'training/recovery.pt') != state['recovery_sha256']:
            raise ValueError('Initial recovery changed after CPU precheck')
        # On retry fit itself verifies the newer checkpoint's unchanged identity
        # and restores its model, optimizer, RNG and cursor. Never rewrite it.
        now = time.time()
        seconds = min(soft_deadline - now - STARTUP_RESERVE_SECONDS,
                      hard_deadline - now - STARTUP_RESERVE_SECONDS - EXPORT_RESERVE_SECONDS)
        if seconds <= 0:
            state['phase'] = 'budget_exhausted'
            raise TimeoutError('Original continuation budget cannot cover cache startup and training')
        attempt.update({'phase': 'fit', 'fit_called_unix': now, 'fit_seconds': seconds,
                        'startup_reserve_seconds': STARTUP_RESERVE_SECONDS,
                        'export_reserve_seconds': EXPORT_RESERVE_SECONDS})
        _write(marker, state)
        runs.commit()
        if kind == 'main':
            from pretrained_ctc_worker import fit
        else:
            from indra_ctc_worker import fit
        result = fit(runs.commit, seconds=seconds)
        runs.reload()
        attempt.update({'phase': 'returned', 'finished_unix': time.time()})
        state.update({'phase': 'training_returned', 'finished_unix': time.time(), 'result': result,
                      'next_action': 'CPU ONNX/quantization/streaming evaluation of exported selected checkpoint'})
        _write(marker, state)
        runs.commit()
        return state
    except Exception as error:
        attempt.update({'phase': 'failed', 'failed_unix': time.time(), 'error': repr(error)})
        state.update({'phase': 'budget_exhausted' if state['phase'] == 'budget_exhausted' else 'failed',
                      'error': repr(error), 'failed_unix': time.time()})
        _write(marker, state)
        runs.commit()
        raise
    finally:
        watchdog.cancel()


@app.function(image=main_image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152),
              timeout=3000, scaledown_window=5, volumes=volumes, max_containers=1)
def train_main(claim: str):
    return _train('main', claim)


@app.function(image=small_image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152),
              timeout=2700, scaledown_window=5, volumes=volumes, max_containers=1)
def train_small(claim: str):
    return _train('small', claim)


@app.local_entrypoint()
def main(action: str = 'check-main'):
    if action == 'main':
        precheck = precheck_main.remote(reserve=True)
        print(json.dumps({'precheck': precheck}, indent=2), flush=True)
        result = train_main.remote(precheck['claim'])
    elif action == 'small':
        precheck = precheck_small.remote(reserve=True)
        print(json.dumps({'precheck': precheck}, indent=2), flush=True)
        result = train_small.remote(precheck['claim'])
    elif action == 'check-main':
        result = precheck_main.remote()
    elif action == 'check-small':
        result = precheck_small.remote()
    else:
        raise ValueError('Choose main, small, check-main or check-small')
    out = HERE / 'artifacts/compact_ctc/continuations'
    out.mkdir(parents=True, exist_ok=True)
    (out / (CONTINUATION + '_' + action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
