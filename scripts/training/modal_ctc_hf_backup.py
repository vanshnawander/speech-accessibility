"""Bounded CPU-only preservation and private HF upload of live CTC checkpoints."""
import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
DEFAULT_REPO = 'vanshnawander/sapc2-streaming-ctc-20261018'
app = modal.App('sapc2-ctc-private-hf-backup')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
claims = modal.Dict.from_name('sapc2-ctc-hf-backup-claims', create_if_missing=True)
if modal.is_local():
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        raise RuntimeError('Authenticated Hugging Face write token required')
    secret = modal.Secret.from_dict({'HF_TOKEN': token})
else:
    secret = modal.Secret.from_dict({})
image = (modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('huggingface-hub==1.28.0')
    .env({'PYTHONPATH': '/app', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
          'HF_HUB_DISABLE_TELEMETRY': '1', 'CUDA_VISIBLE_DEVICES': ''})
    .add_local_file(HERE / 'scripts/training/ctc_hf_backup_worker.py', '/app/ctc_hf_backup_worker.py'))
image = image.add_local_dir(HERE / 'artifacts/compact_ctc/frozen_sources', '/app/backup_assets/frozen_sources')
for relative in ('scripts/training/ctc_hf_backup_worker.py', 'scripts/training/modal_ctc_hf_backup.py',
                 'scripts/training/indra_ctc.py', 'scripts/training/modal_ctc_resume.py',
                 'scripts/evaluation/indra_ctc_cpu_worker.py',
                 'scripts/evaluation/pretrained_ctc_cpu_optimize.py'):
    image = image.add_local_file(HERE / relative, '/app/backup_assets/' + relative)


@app.function(image=image, cpu=2, memory=4096, timeout=32700, retries=0,
              volumes={'/runs': runs}, secrets=[secret], max_containers=1)
def backup(repo_id=DEFAULT_REPO, allocation='original_20261018_v1', deadline_utc=''):
    from ctc_hf_backup_worker import watch, ALLOCATIONS
    if allocation not in ALLOCATIONS:
        raise ValueError('Unknown explicitly authorized HF allocation')
    runs.reload()
    claim = {'repo_id': repo_id, 'call_id': modal.current_function_call_id()}
    key = 'compact_ctc_20261018' if allocation == 'original_20261018_v1' else 'compact_ctc_20261018:' + allocation
    if not claims.put(key, claim, skip_if_exists=True):
        previous = claims[key]
        try:
            modal.FunctionCall.from_id(previous['call_id']).get(timeout=0)
        except TimeoutError:
            raise RuntimeError('CTC backup is still running; duplicate launch refused') from None
        except Exception:
            pass
        claims[key] = claim
    return watch(runs.commit, runs.reload, repo_id, allocation=allocation, deadline_utc=deadline_utc)


@app.function(image=image, cpu=.25, memory=256, timeout=60, volumes={'/runs': runs})
def status():
    from ctc_hf_backup_worker import BACKUP
    runs.reload()
    return {path.name: json.loads(path.read_text()) for path in (
        BACKUP / 'status.json', BACKUP / 'upload_error.json', BACKUP / 'verified.json',
        BACKUP / 'drain_proof.json') if path.is_file()}


@app.function(image=image, cpu=2, memory=4096, timeout=600, retries=0,
              volumes={'/runs': runs}, secrets=[secret], max_containers=1)
def drain(repo_id=DEFAULT_REPO, allocation='original_20261018_v1'):
    from ctc_hf_backup_worker import drain_once
    runs.reload()
    return drain_once(runs.commit, runs.reload, repo_id, allocation)


@app.function(image=image, cpu=2, memory=4096, timeout=1200, retries=0,
              volumes={'/runs': runs}, secrets=[secret], max_containers=1)
def finalize(repo_id=DEFAULT_REPO, allocation='original_20261018_v1'):
    from ctc_hf_backup_worker import finalize as finalize_all
    key = 'compact_ctc_20261018_finalization:' + allocation
    if not claims.put(key, {'repo_id': repo_id, 'call_id': modal.current_function_call_id()}, skip_if_exists=True):
        raise RuntimeError('The bounded final HF upload has already been claimed')
    return finalize_all(runs.commit, runs.reload, repo_id, allocation)


@app.function(image=image, cpu=2, memory=4096, timeout=300, retries=0,
              volumes={'/runs': runs}, secrets=[secret], max_containers=1)
def audit(repo_id=DEFAULT_REPO):
    from ctc_hf_backup_worker import audit_private_backup
    return audit_private_backup(runs.commit, runs.reload, repo_id)


@app.local_entrypoint()
def main(action: str = 'watch', repo_id: str = DEFAULT_REPO,
         allocation: str = 'original_20261018_v1', deadline_utc: str = ''):
    if action == 'watch':
        result = backup.remote(repo_id, allocation, deadline_utc)
    elif action == 'status':
        result = status.remote()
    elif action == 'drain':
        result = drain.remote(repo_id, allocation)
    elif action == 'finalize':
        result = finalize.remote(repo_id, allocation)
    elif action == 'audit':
        result = audit.remote(repo_id)
    else:
        raise ValueError(action)
    print(json.dumps(result, indent=2))
