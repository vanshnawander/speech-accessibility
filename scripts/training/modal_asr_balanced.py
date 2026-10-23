"""Isolated full-weight SOAP -> PPO continuation of Cohere epoch 3 / Moonshine Tiny."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE=Path('/runs/experiments/asr_balanced_fast_rl_20261021_v2')
app=modal.App('sapc2-balanced-fast-rl-20261021')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,
 '/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
 '/source':modal.Volume.from_name('research-release',create_if_missing=False),
 '/model':modal.Volume.from_name('sapc2-cohere-transcribe-model',create_if_missing=False),
 '/tiny':modal.Volume.from_name('sapc2-moonshine-tiny-model',create_if_missing=False)}
cpu_image=modal.Image.debian_slim(python_version='3.12')
if modal.is_local():
    # Only the host constructs images from the established parent recipes.
    from huggingface_hub import get_token
    hf_token=get_token()
    if not hf_token:raise RuntimeError('Authenticated HF token required to restore archived parents')
    hf_secret=modal.Secret.from_dict({'HF_TOKEN':hf_token})
    from asr_balanced_images import cohere_image as make_cohere_image
    cohere_base=make_cohere_image(HERE)
    from modal_moonshine_tiny import base_image as tiny_unmounted,with_sources,score_image as tiny_score_base
    tiny_base=with_sources(tiny_unmounted.uv_pip_install('nvidia-ml-py==13.580.82').env({'CUBLAS_WORKSPACE_CONFIG':':4096:8'}).uv_pip_install('rapidfuzz==3.14.3'))
    def sources(image):
        for name in ('asr_soap.py','asr_ppo.py','asr_balanced_worker.py','asr_balanced_rl.py'):
            image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
        return image
    cpu_image=cpu_image.add_local_file(HERE/'scripts/training/asr_balanced_worker.py','/app/asr_balanced_worker.py')
    runtime_secret=modal.Secret.from_dict({'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    cohere_image=sources(cohere_base)
    tiny_image=sources(tiny_base)
    score_image=sources(tiny_score_base)
else:
    hf_secret=modal.Secret.from_dict({})
    runtime_secret=modal.Secret.from_dict({})
    cohere_image=tiny_image=score_image=cpu_image


@app.function(image=cohere_image,cpu=4,memory=8192,timeout=3600,volumes=volumes,secrets=[hf_secret],max_containers=1)
def restore_parents():
    import os,shutil,hashlib
    os.environ['HF_HUB_OFFLINE']='0'
    from huggingface_hub import hf_hub_download,constants
    constants.HF_HUB_OFFLINE=False
    runs.reload()
    selections=[('vanshnawander/cohere-transcribe-sapc2-lora-20261014','74b3aa4cdaeb10d2c1b615e78dc8b874a57d3a18',
      'snapshots/step_011044/adapter',Path('/runs/experiments/cohere_lora_20261014_v1/snapshots/step_011044/adapter'),
      ['adapter_config.json','adapter_model.safetensors'],'adapter_model.safetensors',
      '6ea5beed98ea95d0a2f57536c35ab97c5cb716305cbdd1f560eb4832837357d3'),
      ('vanshnawander/sapc2-asr-best-checkpoints-20261019','d85b6c107c2990fa6ea0e01bb9b4a1bae8180bc7',
      'moonshine_tiny/model',Path('/runs/experiments/moonshine_tiny_20261016_v1/snapshots/step_006535'),
      ['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','preprocessor_config.json'],
      'model.safetensors','352b7e4380b2447126aecf2dba05c68ca04461b1c553f8fe0c823363d9f5db12')]
    records=[]
    for repo,revision,prefix,destination,names,weight,expected in selections:
        destination.mkdir(parents=True,exist_ok=True)
        for name in names:
            target=destination/name
            if target.exists():continue
            cached=hf_hub_download(repo,prefix+'/'+name,revision=revision,local_files_only=False)
            shutil.copyfile(cached,target)
        actual=hashlib.file_digest((destination/weight).open('rb'),'sha256').hexdigest()
        if actual!=expected:raise RuntimeError('Restored parent hash mismatch')
        records.append({'repo':repo,'revision':revision,'destination':str(destination),'sha256':actual})
    ROOT=REMOTE;ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'parent_restore.json').write_text(json.dumps(records,indent=2));runs.commit();return records


@app.function(image=cpu_image,cpu=2,memory=4096,timeout=300,volumes=volumes,max_containers=1)
def inspect():
    import hashlib
    runs.reload()
    parents={'cohere':Path('/runs/experiments/cohere_lora_20261014_v1'),
             'tiny':Path('/runs/experiments/moonshine_tiny_20261016_v1')}
    result={}
    for name,parent in parents.items():
        comparison=json.loads((parent/'comparison.json').read_text())
        tag='epoch_03_full' if name=='cohere' else 'epoch_05_full'
        jobs=json.loads((parent/'evaluation_jobs.json').read_text())
        job=jobs[tag];snapshot=Path(job['snapshot'])
        filename='adapter_model.safetensors' if name=='cohere' else 'model.safetensors'
        weight=snapshot/filename
        digest=hashlib.file_digest(weight.open('rb'),'sha256').hexdigest()
        result[name]={'parent':str(parent),'snapshot':str(snapshot),'sha256':digest,
             'recorded_sha256':job.get('adapter_sha256',job.get('weights_sha256')),
             'data':json.loads((parent/'data/report.json').read_text()),
             'metrics':comparison['epochs']['3'] if name=='cohere' else comparison['full_dev']['5']}
        if digest!=result[name]['recorded_sha256']:raise RuntimeError('Parent checkpoint integrity failed')
    return result


@app.function(image=cohere_image,gpu='L40S',cpu=16,memory=114688,timeout=24*3600,volumes=volumes,secrets=[runtime_secret],max_containers=1)
def fit_cohere(smoke=False,finalize=False):
    return execute('cohere',smoke,finalize)


@app.function(image=tiny_image,gpu=['L4','A10'],cpu=16,memory=65536,timeout=24*3600,volumes=volumes,secrets=[runtime_secret],max_containers=1)
def fit_tiny(smoke=False,finalize=False):
    return execute('tiny',smoke,finalize)


def execute(family,smoke,finalize=False):
    from asr_balanced_worker import train,write,finalize_evaluations
    runs.reload()
    function=fit_cohere if family=='cohere' else fit_tiny
    try:
        # Resume can first reach SOAP eigendecomposition with an already-full allocator.
        # Initialize the same-thread cuSOLVER handle before allocating model/moments.
        if family=='cohere':
            import torch
            torch.linalg.eigh(torch.eye(2,device='cuda'))
            torch.cuda.synchronize();torch.cuda.empty_cache()
            print(json.dumps({'event':'cusolver_initialized','family':family,'gpu':torch.cuda.get_device_name()}),flush=True)
        scorer=lambda tag,limit:score.spawn(family,tag,limit).object_id
        result=finalize_evaluations(family,runs.commit,scorer) if finalize else train(family,runs.commit,scorer,smoke=smoke)
        if result['state'] in ('time_slice','training_complete_evaluation_pending'):
            next_finalize=finalize or result['state']=='training_complete_evaluation_pending'
            call=function.spawn(False,finalize=next_finalize)
            write(REMOTE/family/'continuation.json',{'function_call_id':call.object_id});runs.commit()
        return result
    except Exception as error:
        write(REMOTE/family/'failure.json',{'error':repr(error),'call_id':modal.current_function_call_id(),'smoke':smoke})
        runs.commit();raise


@app.function(image=score_image,cpu=8,memory=16384,timeout=4*3600,volumes=volumes,max_containers=2)
def score(family,tag,limit):
    import glm_asr_nano_dev_worker as official
    runs.reload();official.OUT_ROOT=REMOTE/family/'evaluations'/tag
    official.MODEL_ID='CohereLabs/cohere-transcribe-03-2026' if family=='cohere' else 'moonshine-ai/moonshine-tiny'
    return official.score(runs.commit,limit)


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=24*3600,volumes={'/runs':runs},max_containers=2)
def pipeline(family):
    function=fit_cohere if family=='cohere' else fit_tiny
    runs.reload();folder=REMOTE/family;path=folder/'preflight.json'
    if not path.exists():
        smoke=function.remote(True)
        if smoke['state']!='smoke_passed':raise RuntimeError('Balanced GPU preflight failed')
        runs.reload();path.write_text(json.dumps({'state':'passed','evaluation_execution':'balanced_fast_rl_fp32_v5','smoke':smoke},indent=2));runs.commit()
    call=function.spawn(False,finalize=(folder/'result.json').exists())
    (folder/'launch.json').write_text(json.dumps({'state':'training_launched','training_call_id':call.object_id},indent=2));runs.commit()
    return {'family':family,'training_call_id':call.object_id}


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=180,volumes={'/runs':runs},max_containers=1)
def reserve(family,resume=False):
    runs.reload();folder=REMOTE/family;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reservation.json'
    if path.exists():
        previous=json.loads(path.read_text())
        call_id=previous.get('pipeline_call_id')
        launch=folder/'launch.json'
        if launch.exists():call_id=json.loads(launch.read_text()).get('training_call_id',call_id)
        continuation=folder/'continuation.json'
        if continuation.exists():call_id=json.loads(continuation.read_text())['function_call_id']
        if call_id:
            try:modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError:return {'existing':previous,'active_call_id':call_id}
            except Exception:
                if not resume:return {'failed':previous,'resume_required':True}
            else:
                if not resume:return {'existing':previous}
        elif not resume:return {'existing':previous}
    if (folder/'result.json').exists() and json.loads((folder/'result.json').read_text())['state']=='complete':return {'complete':json.loads((folder/'result.json').read_text())}
    record={'state':'reserved','family':family};path.write_text(json.dumps(record));runs.commit();return record


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=180,volumes={'/runs':runs})
def record_launch(family,call_id):
    runs.reload();path=REMOTE/family/'reservation.json'
    path.write_text(json.dumps({'state':'pipeline_spawned','family':family,'pipeline_call_id':call_id}));runs.commit()


@app.function(image=cpu_image,cpu=1,memory=4096,timeout=180,volumes={'/runs':runs})
def status():
    runs.reload()
    names={'reservation.json','launch.json','latest.json','progress.json','config.json','failure.json','result.json','smoke.json','preflight.json','continuation.json','results.json','status.json'}
    return {str(p.relative_to(REMOTE)):json.loads(p.read_text()) for p in REMOTE.rglob('*.json') if p.name in names and (p.name!='config.json' or p.parent.name in ('cohere','tiny'))}


@app.function(image=cpu_image,cpu=1,memory=4096,timeout=300,volumes={'/runs':runs},max_containers=1)
def bootstrap(family):
    runs.reload();root=REMOTE/family;root.mkdir(parents=True,exist_ok=True)
    if (root/'latest.json').exists():return json.loads((root/'bootstrap.json').read_text())
    old=Path('/runs/experiments/asr_second_order_20261021_v1')/family
    launch=json.loads((old/'launch.json').read_text())
    try:modal.FunctionCall.from_id(launch['training_call_id']).get(timeout=0)
    except TimeoutError:raise RuntimeError('Original trainer still live; wait for committed handoff')
    except Exception:pass
    latest=json.loads((old/'latest.json').read_text())
    if latest['phase']!='sft':raise RuntimeError('Bootstrap requires an SFT checkpoint')
    record={**latest,'checkpoint':str(old/latest['checkpoint']),'source_run':str(old),'source_cursor':latest['cursor'],
        'source_epoch':latest['epoch'],'epoch':0,'cursor':0,'phase_index':0,'bootstrap':True,
        'authorization':'User approved equal sampling of eight merged duration buckets and faster RL; retain learned weights and SOAP moments, begin a new balanced epoch.'}
    (root/'bootstrap.json').write_text(json.dumps(record,indent=2));(root/'latest.json').write_text(json.dumps(record,indent=2));runs.commit();return record


@app.function(image=cpu_image,cpu=1,memory=4096,timeout=24*3600,volumes={'/runs':runs},max_containers=1)
def monitor_and_report():
    """Wait for real full-Dev scores and publish a concrete comparison, not estimates."""
    import time,math
    started=time.monotonic()
    def put(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix('.next');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
    while time.monotonic()-started<19*3600:
        runs.reload();families={};complete=True
        for family in ('cohere','tiny'):
            root=REMOTE/family
            if not (root/'result.json').exists():
                complete=False
                progress=json.loads((root/'progress.json').read_text()) if (root/'progress.json').exists() else {'state':'awaiting_verified_training'}
                families[family]={'state':'training_or_preflight','progress':progress};continue
            trained=json.loads((root/'result.json').read_text())
            jobs=json.loads((root/'evaluation_jobs.json').read_text());metrics=[];pending=[]
            for tag,job in jobs.items():
                path=root/'evaluations'/tag/('full' if not job['limit'] else f"sample_{job['limit']}")/'results.json'
                if path.exists():
                    score=json.loads(path.read_text())
                    expected=job['limit'] or 47929
                    if score['n_utts']!=expected or not all(math.isfinite(score[k]) for k in ('wer','cer')):raise RuntimeError('Invalid final score')
                    metrics.append({'tag':tag,'beams':job['beams'],'records':expected,'wer':score['wer'],'cer':score['cer'],'checkpoint':job['checkpoint']})
                else:pending.append(tag)
            decode_complete=trained['state']=='complete'
            if pending or not decode_complete:complete=False
            result={'state':'complete' if not pending and decode_complete else 'waiting_for_final_decoding_or_scores','training':trained,'metrics':metrics,'pending':pending}
            if not pending and decode_complete:
                full=[m for m in metrics if m['records']==47929]
                result['best_wer']=min(full,key=lambda m:(m['wer'],m['cer']))
                result['best_cer']=min(full,key=lambda m:(m['cer'],m['wer']))
                put(root/'final_comparison.json',result)
            families[family]=result
        put(REMOTE/'report_status.json',{'state':'complete' if complete else 'running','families':families});runs.commit()
        if complete:
            lines=['# Full-weight SOAP and PPO: official Dev results','',
                   '| Model | Stage / epoch | Beam width | Dev recordings | WER | CER |',
                   '| --- | --- | ---: | ---: | ---: | ---: |']
            for family,value in families.items():
                for metric in value['metrics']:
                    if metric['records']==47929:
                        lines.append(f"| {family} | {metric['tag']} | {metric['beams']} | 47,929 | {metric['wer']*100:.4f}% | {metric['cer']*100:.4f}% |")
            (REMOTE/'RESULTS.md').write_text('\n'.join(lines)+'\n');runs.commit();return {'state':'complete','report':str(REMOTE/'RESULTS.md')}
        time.sleep(60)
    call=monitor_and_report.spawn();put(REMOTE/'report_monitor.json',{'state':'continued','call_id':call.object_id});runs.commit()
    return {'state':'time_slice','call_id':call.object_id}


@app.local_entrypoint()
def main(action:str='inspect',family:str='both'):
    if action=='restore':result=restore_parents.remote()
    elif action=='inspect':result=inspect.remote()
    elif action=='status':result=status.remote()
    elif action=='monitor':
        call=monitor_and_report.spawn();result={'state':'monitor_spawned','call_id':call.object_id}
    elif action in ('launch','resume'):
        if action=='launch':
            restore_parents.remote()
            inspect.remote()
        result={}
        for name in (('cohere','tiny') if family=='both' else (family,)):
            if name not in ('cohere','tiny'):raise ValueError(name)
            migration=bootstrap.remote(name)
            reservation=reserve.remote(name,action=='resume')
            if reservation.get('state')!='reserved':result[name]=reservation;continue
            call=pipeline.spawn(name);record_launch.remote(name,call.object_id)
            result[name]={'state':'pipeline_spawned','call_id':call.object_id}
    else:raise ValueError(action)
    output=HERE/'artifacts/asr_balanced_fast_rl_20261021';output.mkdir(parents=True,exist_ok=True)
    (output/f'{action}.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
