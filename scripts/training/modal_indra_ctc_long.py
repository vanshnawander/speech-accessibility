"""Explicit eight-hour allocation for the checkpoint-preserving 1M extension."""
import json
import os
from pathlib import Path
import threading
import time
import uuid

import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app=modal.App('sapc2-indra-1m-long-resume')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,
         '/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
         '/source':modal.Volume.from_name('research-release',create_if_missing=False)}
claims=modal.Dict.from_name('sapc2-indra-ctc-1m-fit-v2-claims',create_if_missing=False)
ACTIVE='__active_allocation__'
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
                 'pretrained_ctc_worker.py','pretrained_ctc_stream.py','indra_ctc.py',
                 'indra_ctc_worker.py','indra_ctc_feature_kd.py','modal_indra_ctc_feature_kd.py',
                 'indra_fit_resume_handoff.py','indra_ctc_long_resume.py','modal_indra_ctc_long.py'):
        image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
    return image.add_local_file(HERE/'scripts/evaluation/glm_asr_nano_dev_worker.py','/app/glm_asr_nano_dev_worker.py')


image=mount_sources(base_image)
cpu_image=mount_sources(base_image.env({'CUDA_VISIBLE_DEVICES':''}))


@app.function(image=cpu_image,cpu=(4,4),memory=(16384,16384),timeout=900,
              volumes=volumes,retries=0,max_containers=1)
def prepare(allocation):
    if claims.get(ACTIVE) is not None:raise RuntimeError('A 1M allocation is already active')
    claim={'allocation':allocation,'root':'indra_ctc_1m_fit_v3','reserved_unix':time.time(),
           'deadline_unix':time.time()+28800,'automatic_retry':False,
           'authorization':'User requested more epochs from checkpoints and lifted GPU budget cap'}
    if not claims.put(ACTIVE,claim,skip_if_exists=True):raise RuntimeError('Concurrent 1M allocation refused')
    try:
        import indra_ctc_long_resume as worker
        runs.reload();report=worker.prepare(runs.commit)
        if report.get('passed') is not True:raise RuntimeError('CPU continuation preflight did not pass')
        claim.update({'config_sha256':report['config_sha256'],'adapter_sources':worker.source_identity(),
                      'start_step':report['step'],'target_epochs':report['target_epochs']})
        if not claims.put(allocation,claim,skip_if_exists=True):raise RuntimeError('Allocation identifier already used')
        if (claims.get(ACTIVE) or {}).get('allocation')!=allocation:raise RuntimeError('Allocation lock ownership changed')
        claims.put(ACTIVE,claim)
        worker_root=worker.ROOT/'training/allocations';worker_root.mkdir(exist_ok=True)
        import indra_ctc_feature_kd as original
        original.write_json(worker_root/(allocation+'_long.json'),claim);runs.commit()
        return claim
    except Exception:
        if (claims.get(ACTIVE) or {}).get('allocation')==allocation:claims.pop(ACTIVE)
        raise


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(49152,49152),timeout=28800,
              scaledown_window=5,volumes=volumes,retries=0,max_containers=1)
def train(allocation):
    started=time.monotonic();claim=claims.get(allocation)
    if not claim or (claims.get(ACTIVE) or {}).get('allocation')!=allocation:
        raise RuntimeError('Long 1M allocation does not own its branch lock')
    if time.time()>=claim['deadline_unix']:raise RuntimeError('Long allocation expired')
    if not claims.put(allocation+':long-started',{'unix':time.time()},skip_if_exists=True):
        raise RuntimeError('Automatic GPU retries are forbidden')
    timer=threading.Timer(max(.01,claim['deadline_unix']-time.time()-3),lambda:os._exit(124))
    timer.daemon=True;timer.start()
    try:
        import indra_ctc_long_resume as worker
        if worker.source_identity()!=claim['adapter_sources']:raise ValueError('Long continuation adapter changed')
        runs.reload()
        return worker.fit(runs.commit,allocation,claim['deadline_unix'],started)
    finally:
        timer.cancel()
        if (claims.get(ACTIVE) or {}).get('allocation')==allocation:claims.pop(ACTIVE)


@app.local_entrypoint()
def main():
    allocation='long_1m_'+uuid.uuid4().hex[:16]
    claim=prepare.remote(allocation)
    print(json.dumps({'long_allocation_reserved':claim}),flush=True)
    result=train.remote(allocation)
    out=HERE/'artifacts/compact_ctc/long_resume';out.mkdir(exist_ok=True)
    (out/'1m.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
