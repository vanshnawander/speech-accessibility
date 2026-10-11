"""Download the final Qwen model when its detached Modal run completes."""

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from watch_modal_training import write_status

ROOT = _PROJECT_ROOT
# Resolve Modal beside the active Python interpreter (fi-bench for local commands).
MODAL = Path(sys.executable).with_name("modal")
VOLUME = 'sapc2-training-runs'


def listing(remote):
    """Read a JSON directory listing from the Modal training volume without mutating remote files."""
    result = subprocess.run([str(MODAL),'volume','ls',VOLUME,remote,'--json'],
                            check=True,capture_output=True,text=True,timeout=120)
    return json.loads(result.stdout)


def download(remote_file, local_file):
    """Download a completed remote checkpoint member to its requested local path."""
    subprocess.run([str(MODAL),'volume','get','--force',VOLUME,remote_file,str(local_file)],
                   check=True,timeout=3600)


def finalize(remote, target, rows):
    """Verify and download Qwen checkpoint shards and metadata after a completed training run."""
    from safetensors import safe_open
    target.mkdir(parents=True,exist_ok=True)
    names = {Path(row['Filename']).name for row in rows if row['Type']=='file'}
    required={'config.json','preprocessor_config.json','tokenizer_config.json',
              'training_summary.json','finetuned_dev_metrics.json','run_result.json'}
    if not required <= names:
        raise RuntimeError(f'Final Qwen export is incomplete: {required-names}')
    for name in required:
        download(f'{remote}/{name}',target/name)
    metrics=json.loads((target/'finetuned_dev_metrics.json').read_text())
    if metrics['n_utts']!=200:
        raise RuntimeError('Final Qwen metric did not evaluate 200 Dev recordings')
    allowed={name for name in names if name.endswith(('.safetensors','.json','.txt','.jinja'))
             and not name.endswith('_predictions.csv')}
    if not any(name.endswith('.safetensors') for name in allowed):
        raise RuntimeError('No final Qwen weight files are available')
    for name in sorted(allowed-required):
        download(f'{remote}/{name}',target/name)
    if (target/'model.safetensors.index.json').is_file():
        index=json.loads((target/'model.safetensors.index.json').read_text())
        if not set(index['weight_map'].values()) <= allowed:
            raise RuntimeError('The Qwen export is missing an indexed weight shard')
    tensors=0
    hashes={}
    for name in sorted(allowed):
        path=target/name
        if name.endswith('.safetensors'):
            with safe_open(path,framework='pt',device='cpu') as handle:
                tensors+=len(list(handle.keys()))
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):
                digest.update(block)
        hashes[name]=digest.hexdigest()
    if not tensors:
        raise RuntimeError('The final Qwen weights contain no tensors')
    manifest={'remote':remote,'dev_metrics':metrics,'weight_tensors':tensors,'sha256':hashes}
    (target/'download_verified.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    """Monitor a Qwen run, persist watcher status, and download the final model once training has completed."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='full_main_v2')
    parser.add_argument('--poll-seconds',type=int,default=300)
    parser.add_argument('--max-hours',type=float,default=48)
    args=parser.parse_args()
    if Path(args.run_name).name!=args.run_name or args.run_name in ('.','..',''):
        raise ValueError('Specify a simple Qwen run name')
    if args.poll_seconds<30 or args.max_hours<=0:
        raise ValueError('Invalid watch interval or timeout')
    remote=f'model_candidates/qwen3_asr_1_7b/{args.run_name}'
    target=ROOT/'trained_models'/f'qwen3_asr_1_7b_{args.run_name}'
    status=ROOT/'artifacts'/f'qwen_{args.run_name}_watch_status.json'
    deadline=time.monotonic()+args.max_hours*3600
    while time.monotonic()<deadline:
        try:
            rows=listing(remote)
            if any(Path(row['Filename']).name=='run_result.json' for row in rows):
                manifest=finalize(remote,target,rows)
                write_status(status,state='complete',model=str(target),metrics=manifest['dev_metrics'])
                return
            write_status(status,state='waiting',remote=remote)
        except Exception as error:
            write_status(status,state='retry',error=str(error),remote=remote)
        time.sleep(args.poll_seconds)
    write_status(status,state='timed_out',remote=remote)
    raise TimeoutError('Qwen did not finish within the configured watch period')


if __name__=='__main__':
    main()
