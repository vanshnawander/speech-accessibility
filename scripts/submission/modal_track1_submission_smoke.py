"""Exercise the actual full-step-300 Track 1 submission class on a small Modal GPU."""
from pathlib import Path
import json
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-track1-submission-smoke')
runs = modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared',create_if_missing=False)
source = modal.Volume.from_name('research-release',create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.9.1','torchaudio==2.9.1','torchvision==0.24.1',
                         'transformers==5.16.1','tokenizers==0.23.2','safetensors==0.8.0',
                         'accelerate==1.14.0','numpy==2.2.6','librosa==0.11.0',
                         'soundfile==0.13.1','scipy==1.17.1','huggingface-hub==1.28.0')
         .env({'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
         .add_local_file(ROOT/'submissions/track1/ultra_full_step0300/model.py','/app/track1/model.py')
         .add_local_file(ROOT/'submissions/track1/ultra_full_step0300/setup.sh','/app/track1/setup.sh'))


@app.function(image=image,gpu='L4',cpu=4,memory=16384,timeout=1800,
              volumes={'/runs':runs,'/prepared':prepared,'/source':source})
def smoke():
    """Verify packaged hashes, CUDA initialization and real-WAV prediction without changing training."""
    import csv
    import hashlib
    import sys
    import time
    import torch
    import torchaudio
    import torchvision
    folder = Path('/runs/experiments/parakeet_ultra_full_from_merged_v2/main/last_model_bf16')
    report = json.loads((folder/'export_report.json').read_text())
    for filename, expected in report['files_sha256'].items():
        with (folder/filename).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                raise RuntimeError('Export file hash mismatch: '+filename)
    (Path('/app/track1')/'base_model').symlink_to(folder,target_is_directory=True)
    sys.path.insert(0,'/app/track1')
    from model import Model
    with Path('/source/SAPC2-train-dev/manifest/Dev.csv').open(newline='') as stream:
        record = next(r for r in csv.DictReader(stream) if 3 <= float(r['duration']) <= 8)
    audio = Path('/prepared')/record['audio_filepath']
    if not audio.is_file():
        audio = Path('/prepared/dev')/record['speaker']/(record['id']+'_16kHz.wav')
    started = time.perf_counter()
    model = Model()
    loaded = time.perf_counter()
    if next(model.model.parameters()).device.type != 'cuda':
        raise RuntimeError('Track 1 submission did not initialize on CUDA')
    if next(model.model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError('Submission dtype differs from the evaluated BF16 export')
    text = model.predict(str(audio))
    if not isinstance(text,str) or not text.strip():
        raise RuntimeError('Actual submission prediction failed')
    result = {'passed':True,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
              'torchaudio':torchaudio.__version__,'torchvision':torchvision.__version__,
              'export_report':report,'audio_id':record['id'],'prediction':text,
              'load_seconds':loaded-started,'predict_seconds':time.perf_counter()-loaded,
              'wrapper_sha256':hashlib.sha256(Path('/app/track1/model.py').read_bytes()).hexdigest(),
              'setup_sha256':hashlib.sha256(Path('/app/track1/setup.sh').read_bytes()).hexdigest(),
              'verification_scope':'actual Model class and evaluated export on matching CUDA dependencies; not a full-Dev benchmark'}
    print(json.dumps(result,indent=2),flush=True)
    return result


@app.local_entrypoint()
def main():
    """Save the actual interface smoke evidence locally."""
    result = smoke.remote()
    destination = ROOT/'artifacts/parakeet_full_followup/submission_class_smoke.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
