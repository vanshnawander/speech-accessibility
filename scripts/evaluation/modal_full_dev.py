"""Full official Parakeet Dev validation on one L40S, followed by CPU scoring."""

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

from pathlib import Path
import json
import modal

HERE = _PROJECT_ROOT
app = modal.App('sapc2-parakeet-full-dev')
source = modal.Volume.from_name('research-release',create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared',create_if_missing=False)
runs = modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
models = modal.Volume.from_name('speech-parakeet-model',create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('torch==2.9.1','transformers==5.16.1','tokenizers==0.23.2',
                   'safetensors==0.8.0','peft==0.20.0','accelerate==1.14.0',
                   'numpy==2.2.6','librosa==0.11.0','soundfile==0.13.1',
                   'scipy==1.17.1','huggingface-hub==1.28.0')
    .apt_install('build-essential','git')
    .uv_pip_install('torchmetrics==1.8.2','lightning-utilities==0.15.2')
    .run_commands(
        'git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
        'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
        'make -C /opt/SCTK config',
        'make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
        'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1')
    .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','HF_HUB_OFFLINE':'1',
          'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'12'})
    .add_local_file(HERE/'scripts/evaluation/parakeet_full_dev_worker.py','/app/parakeet_full_dev_worker.py')
    .add_local_file(HERE/'trained_models/parakeet_ultra/lora_l40s_b32_parallel/step_004600/snapshot.json',
                    '/app/parakeet_snapshot.json')
    .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
)


@app.function(image=image,gpu='L40S',cpu=12,memory=65536,timeout=24*3600,
              volumes={'/source':source,'/prepared':prepared,'/runs':runs,'/models':models})
def decode(batch_size:int=32):
    """Run resumable full Dev GPU decoding for the selected Parakeet LoRA checkpoint."""
    from parakeet_full_dev_worker import decode_full_dev
    return decode_full_dev(runs.commit,batch_size)


@app.function(image=image,cpu=8,memory=32768,timeout=7200,
              volumes={'/source':source,'/runs':runs})
def score():
    """Score completed full Dev predictions with the official SCTK pipeline on a CPU worker."""
    from parakeet_full_dev_worker import score_full_dev
    return score_full_dev(runs.commit)


@app.function(image=modal.Image.debian_slim(python_version='3.12'),timeout=24*3600)
def validate(batch_size:int=32):
    # Remote orchestration survives detaching the local Modal CLI.
    """Decode all Dev records, then launch CPU scoring after successful completion."""
    decode.remote(batch_size)
    return score.remote()


@app.local_entrypoint()
def main(action:str='validate',batch_size:int=32):
    """Launch validation or scoring and save the returned report in the local Parakeet artifact folder."""
    if action == 'validate':
        result = validate.remote(batch_size)
    elif action == 'score':
        result = score.remote()
    else:
        raise ValueError(action)
    folder = HERE/'artifacts/parakeet_full_dev_step004600'
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('results.json','wer_cer.json','status.json','config.json','batch_audit.json','predictions.csv'):
        with (folder/name).open('wb') as stream:
            for block in runs.read_file(f'evaluations/parakeet_ultra_step004600_full_dev_v1/{name}'):
                stream.write(block)
    print(json.dumps(result,indent=2))
