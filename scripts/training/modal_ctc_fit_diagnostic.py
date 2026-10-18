"""CPU-preflighted, isolated fifteen-minute diagnostic; original jobs untouched."""
import hashlib
import json
from pathlib import Path
import time
import uuid

import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
BASE=Path('/runs/experiments/compact_ctc_20261016_v1')
SECONDS=900
app=modal.App('sapc2-ctc-fitting-diagnostic')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,
         '/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
         '/source':modal.Volume.from_name('research-release',create_if_missing=False)}
claims=modal.Dict.from_name('sapc2-ctc-fitting-diagnostics',create_if_missing=True)
base_image=(modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1','sox','git','build-essential')
    .uv_pip_install('torch==2.9.1','torchaudio==2.9.1','torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0','numpy==2.2.6',
                    'transformers==4.57.6','protobuf==5.29.5','nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','HF_HUB_OFFLINE':'1',
          'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'}))


def mount_sources(image):
    image=(image.add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
        .add_local_file(HERE/'artifacts/compact_ctc/frozen_sources/main/pretrained_ctc_worker.py',
                       '/app/baseline_main_pretrained_ctc_worker.py'))
    for name in ('compact_ctc.py','compact_ctc_worker.py','moonshine_refinement_utils.py',
                 'pretrained_ctc_worker.py','pretrained_ctc_stream.py','pretrained_ctc_5m_worker.py',
                 'modal_pretrained_ctc_5m.py','ctc_fit_diagnostic.py','modal_ctc_fit_diagnostic.py'):
        image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
    return image.add_local_file(HERE/'scripts/evaluation/glm_asr_nano_dev_worker.py','/app/glm_asr_nano_dev_worker.py')


image=mount_sources(base_image)
cpu_image=mount_sources(base_image.env({'CUDA_VISIBLE_DEVICES':''}))


@app.function(image=cpu_image,cpu=(4,4),memory=(16384,16384),timeout=900,
              volumes=volumes,retries=0,max_containers=1)
def prepare():
    import ctc_fit_diagnostic as worker
    runs.reload()
    report=worker.prepare(runs.commit)
    return {'report':report,'config_sha256':worker.sha(worker.ROOT/'training/config.json')}


@app.function(image=image,gpu='L40S',cpu=(4,4),memory=(16384,16384),timeout=900,
              scaledown_window=5,volumes=volumes,retries=0,max_containers=1)
def diagnose(config_sha,deadline):
    import os
    import threading
    import ctc_fit_diagnostic as worker
    if not claims.put('fit_5m_v2',{'started_unix':time.time(),'deadline':deadline},skip_if_exists=True):
        raise RuntimeError('This isolated GPU diagnostic has already been claimed')
    timer=threading.Timer(max(.01,deadline-time.time()-2),lambda:os._exit(124))
    timer.daemon=True;timer.start()
    try:
        runs.reload()
        if worker.sha(worker.ROOT/'training/config.json')!=config_sha:
            raise ValueError('Diagnostic CPU preparation identity differs')
        return worker.run(runs.commit,deadline_unix=deadline)
    finally:timer.cancel()


@app.local_entrypoint()
def main():
    checked=prepare.remote()
    if checked['report'].get('passed') is not True:raise RuntimeError('CPU gradient/data preflight did not pass')
    result=diagnose.remote(checked['config_sha256'],time.time()+SECONDS)
    out=HERE/'artifacts/compact_ctc/fit_diagnostic';out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
