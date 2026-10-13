"""Cache submission dependency wheels on Modal for offline local Docker verification."""
from pathlib import Path
import json
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-competition-wheelhouse')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)


@app.function(image=modal.Image.debian_slim(python_version='3.11'), cpu=2,
              memory=4096, timeout=1800, volumes={'/runs': runs})
def build():
    """Resolve exact CPU dependency versions on Python 3.11; record wheel hashes."""
    import hashlib
    import subprocess
    import sys
    import tempfile
    import zipfile
    root = Path('/runs/exports/moonshine_cpu_wheelhouse')
    root.mkdir(parents=True, exist_ok=True)
    if (root/'report.json').is_file():
        return json.loads((root/'report.json').read_text())
    with tempfile.TemporaryDirectory() as temporary:
        wheels = Path(temporary)/'wheels'
        wheels.mkdir()
        constraints = Path(temporary)/'constraints.txt'
        constraints.write_text('numpy==2.2.6\n')
        common = [sys.executable,'-m','pip','download','--only-binary=:all:',
                  '--dest',str(wheels),'-c',str(constraints)]
        subprocess.run(common+['--index-url','https://download.pytorch.org/whl/cpu',
                              'torch==2.9.1','torchaudio==2.9.1','torchvision==0.24.1'],check=True)
        subprocess.run(common+['pip','transformers==5.16.1','tokenizers==0.23.2',
                               'safetensors==0.8.0','huggingface-hub==1.28.0',
                               'numpy==2.2.6','librosa==0.11.0','soundfile==0.13.1','scipy==1.17.1'],check=True)
        archive = root/'wheels.zip'
        hashes = {}
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as bundle:
            for wheel in sorted(wheels.glob('*.whl')):
                with wheel.open('rb') as stream:
                    hashes[wheel.name] = hashlib.file_digest(stream,'sha256').hexdigest()
                bundle.write(wheel,wheel.name)
        with archive.open('rb') as stream:
            archive_hash = hashlib.file_digest(stream,'sha256').hexdigest()
    result = {'archive':str(archive),'archive_sha256':archive_hash,'wheel_sha256':hashes,
              'purpose':'Offline package cache for exact competition CPU setup verification'}
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    runs.commit()
    return result


@app.local_entrypoint()
def main(local_only: bool = False):
    """Download and verify the cache; submissions still contain their original setup.sh."""
    import hashlib
    import subprocess
    import sys
    import zipfile
    destination = HERE/'artifacts/moonshine_refinement/runtime_wheels'
    destination.mkdir(parents=True,exist_ok=True)
    result = (json.loads((destination/'report.json').read_text()) if local_only else build.remote())
    archive = destination/'wheels.zip'
    from download_verified_file import download
    download('sapc2-training-runs',result['archive'].removeprefix('/runs/'),archive,result['archive_sha256'])
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != result['archive_sha256']:
            raise RuntimeError('Wheel cache archive hash mismatch')
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != set(result['wheel_sha256']):
            raise RuntimeError('Wheel cache file list mismatch')
        for name, expected in result['wheel_sha256'].items():
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                    raise RuntimeError('Wheel hash mismatch: '+name)
        bundle.extractall(destination/'wheels')
    (destination/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'verified_dependency_cache','path':str(destination/'wheels')}))
