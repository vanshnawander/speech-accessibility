"""CPU-only official SAPC latency audit of the existing immutable Tiny ZIP."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE=Path('/runs/experiments/moonshine_tiny_20261016_v1/cpu_qualification')
EXPECTED_SHA='05ed528ca7122dd033fedfd5b2f43b8db7f7417ad29a9b67277c690b400c8e87'
app=modal.App('sapc2-tiny-official-latency')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,'/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
         '/source':modal.Volume.from_name('research-release',create_if_missing=False)}
image=(modal.Image.from_registry(
    'xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406',
    add_python='3.11')
    .env({'PYTHONPATH':'/app:/app/official_utils:/app/SAPC-template/utils',
          'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
          'TOKENIZERS_PARALLELISM':'false','SAPC_TINY_THREADS':'1','SAPC_TINY_PARTIAL_SECONDS':'2',
          'SAPC_TINY_WINDOW_SECONDS':'20','PYTHONDONTWRITEBYTECODE':'1'})
    .add_local_file(HERE/'scripts/evaluation/moonshine_tiny_official_latency.py','/app/moonshine_tiny_official_latency.py')
    .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
    .add_local_dir(HERE/'artifacts/compact_ctc/track2_official/utils','/app/official_utils')
    .add_local_file(HERE/'artifacts/compact_ctc/track2_official/track2_starting_kit/local_decode.py','/app/track2_decode.py')
    .add_local_file(HERE/'artifacts/compact_ctc/track2_official/source.json','/app/track2_official_source.json'))


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=2700,
              volumes=volumes,retries=0,max_containers=1)
def audit():
    runs.reload();out=REMOTE/'official_latency_20261018';out.mkdir(exist_ok=True)
    if (out/'report.json').exists():return json.loads((out/'report.json').read_text())
    archive=REMOTE/'moonshine_tiny_submission.zip'
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=EXPECTED_SHA:raise ValueError('Tiny ZIP differs from qualified artifact')
    with tempfile.TemporaryDirectory(prefix='official_tiny_zip_') as temporary:
        package=Path(temporary)
        with zipfile.ZipFile(archive) as zipped:
            if len(zipped.namelist())!=len(set(zipped.namelist())):raise ValueError('Duplicate ZIP members')
            for name in zipped.namelist():
                if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe ZIP path')
            zipped.extractall(package)
        hashes=json.loads((package/'SHA256SUMS.json').read_text())
        for name,expected in hashes.items():
            with (package/name).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:raise ValueError('ZIP member differs: '+name)
        started=time.monotonic()
        subprocess.run(['bash',str(package/'setup.sh')],check=True,timeout=600)
        setup_seconds=time.monotonic()-started
        print(json.dumps({'exact_zip_setup_seconds':setup_seconds}),flush=True)
        command=['/opt/sapc_moonshine_tiny/bin/python','/app/moonshine_tiny_official_latency.py',str(package),str(out)]
        process=subprocess.Popen(command,start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic()-started>2500:raise TimeoutError('Bounded official latency audit exceeded runtime')
                runs.commit();time.sleep(10)
            if process.returncode:raise RuntimeError('Official Tiny latency worker failed: '+str(process.returncode))
        finally:
            if process.poll() is None:
                import signal
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            runs.commit()
        report=json.loads((out/'report.json').read_text())
        report['setup_seconds']=setup_seconds
        return report


@app.local_entrypoint()
def main():
    result=audit.remote()
    out=HERE/'artifacts/moonshine_tiny/latency_audit';out.mkdir(parents=True,exist_ok=True)
    (out/'official_latency.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
