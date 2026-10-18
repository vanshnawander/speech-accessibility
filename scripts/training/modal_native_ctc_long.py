"""Long, explicitly requested continuation of the existing native CTC runs.

The original training source/config and exact recovery remain unchanged.
Sequential cosine segments run in one GPU container, reusing the checked RAM
feature cache. Each segment saves full immutable state before the next begins.
"""
import hashlib
import json
from pathlib import Path
import time
import uuid

import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
BASE=Path('/runs/experiments/compact_ctc_20261016_v1')
HOURS=8
app=modal.App('sapc2-native-ctc-long-resume')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,
         '/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
         '/source':modal.Volume.from_name('research-release',create_if_missing=False)}
claims=modal.Dict.from_name('sapc2-native-compression-v2-claims',create_if_missing=False)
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
                 'modal_pretrained_ctc_5m.py'):
        image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
    return image.add_local_file(HERE/'scripts/evaluation/glm_asr_nano_dev_worker.py','/app/glm_asr_nano_dev_worker.py')


image=mount_sources(base_image)
cpu_image=mount_sources(base_image.env({'CUDA_VISIBLE_DEVICES':''}))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


@app.function(image=cpu_image,cpu=(4,4),memory=(16384,16384),timeout=600,
              volumes=volumes,retries=0,max_containers=1)
def prepare(variant,allocation):
    import shutil
    import pretrained_ctc_5m_worker as worker
    if variant not in ('2m','5m'):raise ValueError('Unknown variant')
    runs.reload()
    checked=worker.preflight(runs.commit,variant=variant,resume=True)
    root=worker.variant_spec(variant)['root']
    state=worker.validate_resume(root/'training',checked['config_sha256'])
    key=variant+':active'
    if claims.get(key) is not None:raise RuntimeError('This model still has an active allocation')
    claim={'allocation_id':allocation,'variant':variant,'resume':True,
           'reserved_unix':time.time(),'deadline_unix':time.time()+HOURS*3600,
           'target_epoch':state['epoch']+64,'start_step':state['step'],
           'start_epoch':state['epoch'],'config_sha256':checked['config_sha256'],
           'adapter_sha256':sha(__file__),'automatic_retry':False,
           'authorization':'User requested restarting all variants for substantially more epochs; GPU budget cap lifted'}
    if not claims.put(variant+':'+allocation+':long',claim,skip_if_exists=True):
        raise RuntimeError('This long allocation was already reserved')
    if not claims.put(key,claim,skip_if_exists=True):raise RuntimeError('Concurrent allocation refused')
    folder=root/'allocations';folder.mkdir(exist_ok=True)
    worker.write_json(folder/(allocation+'_long.json'),claim)
    shutil.copy2(__file__,root/'source_snapshot/modal_native_ctc_long.py')
    runs.commit()
    return claim


def continue_native(variant,allocation):
    import gc
    import os
    import threading
    claim=claims.get(variant+':'+allocation+':long')
    if not claim or (claims.get(variant+':active') or {}).get('allocation_id')!=allocation:
        raise RuntimeError('The long allocation does not own the model lock')
    if sha(__file__)!=claim['adapter_sha256']:raise RuntimeError('Continuation adapter changed')
    if time.time()>=claim['deadline_unix']:raise RuntimeError('Long allocation expired')
    if not claims.put(variant+':'+allocation+':long-started',{'unix':time.time()},skip_if_exists=True):
        raise RuntimeError('Automatic GPU retries are forbidden')
    timer=threading.Timer(max(.01,claim['deadline_unix']-time.time()-3),lambda:os._exit(124))
    timer.daemon=True;timer.start()
    try:
        import torch
        import pretrained_ctc_5m_worker as worker
        shared,_=worker.dependencies()
        original_load=shared.load_feature_cache
        cache_manifest=shared.ROOT/'features_batched/complete.json'
        expected_manifest=sha(cache_manifest)
        def load_once():
            if shared.FEATURE_CACHE is None:return original_load()
            report=worker.read_json(cache_manifest)
            if sha(cache_manifest)!=expected_manifest or len(shared.FEATURE_CACHE)!=report['records']:
                raise ValueError('In-memory feature cache identity changed')
            print(json.dumps({'reuse_checked_feature_cache':True,'records':len(shared.FEATURE_CACHE)}),flush=True)
        shared.load_feature_cache=load_once
        root=worker.variant_spec(variant)['root']
        segment=0;previous_step=claim['start_step'];results=[]
        while time.time()<claim['deadline_unix']-900:
            runs.reload()
            latest=worker.read_json(root/'training/latest.json')
            if latest['epoch']>=claim['target_epoch']:break
            segment+=1
            segment_id=allocation+'_s'+str(segment)
            end=min(claim['deadline_unix']-120,time.time()+7200)
            print(json.dumps({'long_resume_segment':segment,'variant':variant,
                'resuming_step':latest['step'],'epoch':latest['epoch'],
                'target_epoch':claim['target_epoch'],'absolute_deadline':claim['deadline_unix']}),flush=True)
            result=worker.fit(runs.commit,started=time.monotonic(),deadline_unix=end,
                              variant=variant,allocation_id=segment_id,resume=True)
            if result['updates_completed']<=previous_step:raise RuntimeError('Continuation made no optimizer updates')
            previous_step=result['updates_completed'];results.append(result)
            worker.write_json(root/'allocations'/(allocation+'_progress.json'),
                {'claim':claim,'segments':results,'latest_step':previous_step})
            runs.commit();gc.collect();torch.cuda.empty_cache()
        return {'claim':claim,'segments':results,'latest_step':previous_step,'resumable':True}
    finally:
        timer.cancel()
        if (claims.get(variant+':active') or {}).get('allocation_id')==allocation:
            claims.pop(variant+':active')


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(49152,49152),timeout=28800,
              scaledown_window=5,volumes=volumes,retries=0,max_containers=1)
def train_2m(allocation):return continue_native('2m',allocation)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(49152,49152),timeout=28800,
              scaledown_window=5,volumes=volumes,retries=0,max_containers=1)
def train_5m(allocation):return continue_native('5m',allocation)


@app.local_entrypoint()
def main(variant:str='5m'):
    if variant not in ('2m','5m'):raise ValueError('Choose 2m or 5m')
    allocation='long_'+uuid.uuid4().hex[:16]
    claim=prepare.remote(variant,allocation)
    print(json.dumps({'long_allocation_reserved':claim}),flush=True)
    result=(train_2m if variant=='2m' else train_5m).remote(allocation)
    out=HERE/'artifacts/compact_ctc/long_resume';out.mkdir(exist_ok=True)
    (out/(variant+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
