"""Five-epoch Cohere LoRA on L40S with official Dev1000 and per-epoch full Dev."""
import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE = Path('/runs/experiments/cohere_lora_20261014_v1')
app = modal.App('sapc2-cohere-lora-five-epochs')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
models = modal.Volume.from_name('sapc2-cohere-transcribe-model', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source, '/model': models}
cpu_image = modal.Image.debian_slim(python_version='3.12')
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.9.1', 'transformers==5.16.1', 'tokenizers==0.23.2',
                         'safetensors==0.8.0', 'accelerate==1.14.0', 'peft==0.20.0',
                         'numpy==2.2.6', 'librosa==0.11.0', 'soundfile==0.13.1',
                         'scipy==1.17.1', 'huggingface-hub==1.28.0', 'sentencepiece==0.2.1',
                         'protobuf==6.33.5', 'torchmetrics==1.8.2', 'lightning-utilities==0.15.2',
                         'nvidia-ml-py==13.580.82')
         .apt_install('build-essential', 'git')
         .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                       'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                       'make -C /opt/SCTK config',
                       'make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
                       'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1')
         .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'HF_HUB_OFFLINE': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '8','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
         .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils'))
for filename in ('cohere_lora_worker.py', 'cohere_transcribe_worker.py', 'moonshine_refinement_utils.py'):
    image = image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
for filename in ('glm_asr_nano_dev_worker.py', 'quick_dev_eval.py'):
    image = image.add_local_file(HERE / 'scripts/evaluation' / filename, '/app/' + filename)
image = image.add_local_file(HERE / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py')
package_image=(modal.Image.debian_slim(python_version='3.11').apt_install('python3-venv')
               .add_local_file(HERE/'submissions/track1/cohere_lora/model.py','/app/submission/model.py',copy=True)
               .add_local_file(HERE/'submissions/track1/cohere_lora/setup.sh','/app/submission/setup.sh',copy=True)
               .add_local_file(HERE/'submissions/track1/cohere_lora/cohere_decoding.py','/app/submission/cohere_decoding.py',copy=True)
               .run_commands('bash /app/submission/setup.sh')
               .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
               .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
               .add_local_file(HERE/'scripts/training/cohere_lora_worker.py','/app/cohere_lora_worker.py')
               .add_local_file(HERE/'scripts/training/cohere_transcribe_worker.py','/app/cohere_transcribe_worker.py')
               .add_local_file(HERE/'scripts/training/moonshine_refinement_utils.py','/app/moonshine_refinement_utils.py')
               .add_local_file(HERE/'scripts/evaluation/glm_asr_nano_dev_worker.py','/app/glm_asr_nano_dev_worker.py')
               .add_local_file(HERE/'submissions/track1/cohere_lora/cohere_decoding.py','/app/cohere_decoding.py')
               .add_local_file(HERE/'scripts/submission/cohere_lora_package_worker.py','/app/cohere_lora_package_worker.py'))


@app.function(image=cpu_image, cpu=4, memory=16384, timeout=1800, volumes=volumes)
def inspect_data():
    import csv
    import hashlib
    train = Path('/source/SAPC2-train-dev/manifest/Train.csv')
    rows = list(csv.DictReader(train.open()))
    durations = sorted(float(r['duration']) for r in rows)
    missing = []
    for r in rows:
        path = Path('/prepared') / r['audio_filepath']
        if not path.is_file():
            missing.append(r['id'])
    return {'records': len(rows), 'speakers': len({r['speaker'] for r in rows}),
            'fields': list(rows[0]), 'example': rows[0],
            'audio_hours': sum(durations)/3600, 'max_duration': max(durations),
            'min_duration': min(durations), 'over60': sum(d>60 for d in durations),
            'over180': sum(d>180 for d in durations), 'missing_audio': len(missing),
            'missing_examples': missing[:10], 'sha256': hashlib.file_digest(train.open('rb'),'sha256').hexdigest()}


@app.function(image=image, cpu=12, memory=65536, timeout=4*3600, volumes=volumes)
def audit():
    from cohere_lora_worker import prepare
    return prepare(runs.commit)


@app.function(image=image, cpu=4, memory=32768, timeout=1800, volumes=volumes)
def plan_audit():
    from cohere_lora_worker import read_data,plan_epoch,write_json
    runs.reload()
    config=json.loads((REMOTE/'training/config.json').read_text())
    report,rows=read_data()
    def duration_bin(index):
        duration=float(rows[index]['duration'])
        return 0 if duration<=3 else 1 if duration<=8 else 2 if duration<=20 else 3
    epochs=[]
    for epoch in range(5):
        plan=plan_epoch(rows,epoch,config['policy'])
        seen=set(); mixed=0; sizes=[]; quarters=[]
        for quarter in range(4):
            counts=[0]*4
            for update in plan[len(plan)*quarter//4:len(plan)*(quarter+1)//4]:
                bins=set()
                for group in update:
                    sizes.append(len(group))
                    longest=max(float(rows[i]['duration']) for i in group)
                    width=max(len(rows[i]['tokens'])+len(rows[i]['decoder_context'])+8 for i in group)
                    if len(group)>config['policy']['max_items'] or len(group)*longest>config['policy']['padded_seconds'] or len(group)*longest**2>config['policy']['attention_cost'] or len(group)*width>config['policy']['padded_decoder_tokens']:
                        raise RuntimeError('Production batch exceeds memory bounds')
                    for index in group:
                        if index in seen: raise RuntimeError('Training unit visited twice')
                        seen.add(index); bucket=duration_bin(index); counts[bucket]+=1; bins.add(bucket)
                mixed+=len(bins)>1
            quarters.append(counts)
        if len(seen)!=len(rows) or len(plan)!=config['steps_per_epoch'][epoch]:
            raise RuntimeError('Production epoch coverage/step count differs')
        epochs.append({'epoch':epoch+1,'optimizer_updates':len(plan),'training_units':len(seen),
                       'unique_recordings':len({rows[i]['record_id'] for i in seen}),
                       'microbatch_min':min(sizes),'microbatch_max':max(sizes),'microbatch_mean':sum(sizes)/len(sizes),
                       'effective_records_mean':len(rows)/len(plan),'updates_with_multiple_duration_bins':mixed,
                       'quarter_duration_counts':quarters,'every_unit_exactly_once':True,'all_padding_bounds_pass':True})
    result={'policy':config['policy'],'duration_bins':['<=3','3-8','8-20','>20'],
            'official_train_records':report['official_train_records'],'epochs':epochs}
    write_json(REMOTE/'data/plan_audit.json',result); runs.commit(); return result


@app.function(image=image, gpu='L40S', cpu=16, memory=98304, timeout=4*3600,
              volumes=volumes, max_containers=1)
def benchmark():
    from cohere_lora_worker import benchmark as worker
    return worker(runs.commit)


@app.function(image=image, gpu='L40S', cpu=16, memory=98304, timeout=4*3600,
              volumes=volumes, max_containers=1)
def smoke():
    from cohere_lora_worker import recovery_smoke
    return recovery_smoke(runs.commit)


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=3600,
              volumes=volumes, max_containers=1)
def inference_smoke():
    runs.reload()
    from cohere_lora_worker import generation_smoke
    return generation_smoke(runs.commit)


@app.function(image=image, gpu='L40S', cpu=16, memory=65536, timeout=1800,
              volumes=volumes,max_containers=1)
def eval_profile():
    import time
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from cohere_lora_worker import load_model,predict_batch,official,write_json
    runs.reload(); torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    model,processor,_=load_model(REMOTE/'snapshots/step_000000/adapter',training=False)
    if any(torch.count_nonzero(p).item() for n,p in model.named_parameters() if 'lora_B' in n):
        raise RuntimeError('Only a zero-adapter baseline may bypass adapter evaluation')
    all_rows=official.manifest_rows()
    short=[r for r in all_rows if float(r['duration'])<=8][:16]
    long=[r for r in all_rows if 8<float(r['duration'])<=35][:16]
    rows=short+long+official.manifest_rows(-1)
    with ThreadPoolExecutor(max_workers=8) as readers:
        # Warm kernels and features, then measure the same inputs under both paths.
        predict_batch(model,processor,rows[:2],readers)
        start=time.monotonic(); normal=predict_batch(model,processor,rows,readers); native=time.monotonic()-start
        with model.disable_adapter():
            start=time.monotonic(); disabled=predict_batch(model,processor,rows,readers); bare=time.monotonic()-start
    result={'records':len(rows),'all_adapter_B_zero':True,'identical_outputs_and_cap_flags':normal==disabled,
            'unmerged_peft_seconds':native,'disabled_zero_adapter_seconds':bare,'speedup':native/bare,
            'gpu':torch.cuda.get_device_name()}
    write_json(REMOTE/'eval_profile.json',result); runs.commit(); return result


@app.function(image=image, gpu='L40S', cpu=16, memory=98304, timeout=24*3600,
              volumes=volumes, max_containers=1)
def export(epoch=5):
    runs.reload()
    from cohere_lora_worker import export_and_decode
    return export_and_decode(runs.commit,epoch)


@app.function(image=package_image, gpu='L40S', cpu=8, memory=65536, timeout=4*3600,
              volumes=volumes, max_containers=1)
def package(selection='best_wer',epoch=5):
    import sys
    sys.path.insert(0,'/opt/sapc_cohere_venv/lib/python3.11/site-packages')
    runs.reload()
    from cohere_lora_package_worker import package as worker
    return worker(runs.commit,selection,epoch)


@app.function(image=image, cpu=8, memory=32768, timeout=4*3600, volumes=volumes,
              max_containers=2)
def score(tag='baseline_full', limit=0):
    runs.reload()
    from cohere_lora_worker import official_score
    return official_score(runs.commit,tag,limit)


@app.function(image=image,gpu='L40S',cpu=16,memory=65536,timeout=4*3600,
              volumes=volumes,max_containers=1,retries=2)
def baseline_gpu():
    import torch
    from cohere_lora_worker import load_model,decode_model,write_json
    runs.reload(); torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    snapshot=REMOTE/'snapshots/step_000000/adapter'
    model,processor,_=load_model(snapshot,training=False)
    if any(torch.count_nonzero(p).item() for n,p in model.named_parameters() if 'lora_B' in n):
        raise RuntimeError('Nonzero adapters cannot be bypassed')
    write_json(REMOTE/'evaluations/baseline_full/adapter_execution.json',{
        'mode':'exactly_zero_adapters_disabled','proof':json.loads((REMOTE/'eval_profile.json').read_text()),
        'function_call_id':modal.current_function_call_id(),'continuing_existing_predictions':True})
    runs.commit()
    with model.disable_adapter():
        decode_model(runs.commit,model,processor,'baseline_full',0,snapshot)
    return score.remote('baseline_full',0)


@app.function(image=image, gpu='L40S', cpu=16, memory=98304, timeout=24*3600,
              volumes=volumes, max_containers=1)
def fit():
    from cohere_lora_worker import train,write_json
    runs.reload()
    (REMOTE/'training').mkdir(exist_ok=True)
    write_json(REMOTE/'training/active_call.json',{'function_call_id':modal.current_function_call_id()})
    write_json(REMOTE/'workflow.json',{'phase':'training','training_call_id':modal.current_function_call_id(),
               'epochs':5,'train_records':336075,'baseline_full_execution':'parallel L40S'})
    runs.commit()
    try:
        result=train(runs.commit,lambda tag,limit:score.spawn(tag,limit).object_id,
                     schedule_baseline=lambda:baseline_gpu.spawn().object_id)
        if result['state']=='time_slice':
            call=fit.spawn()
            write_json(REMOTE/'training/continuation.json',{'function_call_id':call.object_id})
            runs.commit()
        elif result['state']=='complete':
            call=finalize.spawn()
            write_json(REMOTE/'finalize_call.json',{'function_call_id':call.object_id})
            runs.commit()
        return result
    except Exception as error:
        write_json(REMOTE/'workflow.json',{'phase':'training_failed','error':repr(error)})
        runs.commit()
        raise


@app.function(image=cpu_image, cpu=1, memory=4096, timeout=24*3600,
              volumes={'/runs':runs})
def pipeline():
    def note(phase,**values):
        REMOTE.mkdir(parents=True,exist_ok=True)
        pending=REMOTE/'workflow.next'
        pending.write_text(json.dumps({'phase':phase,**values},indent=2)); pending.replace(REMOTE/'workflow.json'); runs.commit()
    try:
        runs.reload()
        (REMOTE/'launch.json').write_text(json.dumps({'pipeline_call_id':modal.current_function_call_id(),'state':'running'})); runs.commit()
        note('data_audit'); data=audit.remote()
        runs.reload()
        if (REMOTE/'benchmark.json').exists() and json.loads((REMOTE/'benchmark.json').read_text()).get('deterministic'):
            measured=json.loads((REMOTE/'benchmark.json').read_text())
        else:
            note('l40s_benchmark'); measured=benchmark.remote()
        runs.reload()
        previous=json.loads((REMOTE/'smoke.json').read_text()) if (REMOTE/'smoke.json').exists() else {}
        if not previous.get('resume_passed'):
            note('optimizer_recovery_smoke'); previous=smoke.remote()
        if not previous['resume_passed'] or previous['optimizer_step']!=4:
            raise RuntimeError('Exact optimizer/RNG recovery failed')
        note('inference_and_official_scoring_smoke')
        inference_smoke.remote()
        tested=score.remote('smoke_dev32',32)
        longest=score.remote('smoke_longest1',-1)
        if tested['records']!=32 or longest['records']!=1:
            raise RuntimeError('Official GPU inference/scoring smoke failed')
        call=fit.spawn()
        note('training',training_call_id=call.object_id,epochs=5,train_records=data['official_train_records'],
             policy=measured['selected_policy'],smoke=previous)
        return {'training_call_id':call.object_id,'epochs':5,'train_records':data['official_train_records']}
    except Exception as error:
        note('failed',error=repr(error)); raise


@app.function(image=cpu_image, cpu=1, memory=4096, timeout=24*3600,
              volumes={'/runs':runs})
def finalize():
    try:
        return finalize_work()
    except Exception as error:
        (REMOTE/'workflow.json').write_text(json.dumps({'phase':'finalization_failed','error':repr(error)},indent=2))
        runs.commit()
        raise


def finalize_work():
    runs.reload()
    jobs=json.loads((REMOTE/'evaluation_jobs.json').read_text())
    for tag,job in jobs.items():
        try:
            modal.FunctionCall.from_id(job['score_call_id']).get()
        except Exception:
            # Retrying only a terminal scoring failure does not replay optimizer steps.
            score.remote(tag,job['limit'])
    runs.reload()
    epochs={}
    for epoch in range(1,6):
        path=REMOTE/'evaluations'/f'epoch_{epoch:02d}_full/full/results.json'
        metric=json.loads(path.read_text())
        if metric['records']!=47929: raise RuntimeError('Every epoch needs all official Dev predictions')
        epochs[str(epoch)]=metric
    baseline=json.loads((REMOTE/'evaluations/baseline_full/full/results.json').read_text())
    candidates={'0':baseline,**epochs}
    comparison={'baseline':baseline,'epochs':epochs,'best_wer_epoch':min(candidates,key=lambda e:candidates[e]['wer']),
                'best_cer_epoch':min(candidates,key=lambda e:candidates[e]['cer'])}
    (REMOTE/'comparison.json').write_text(json.dumps(comparison,indent=2))
    (REMOTE/'workflow.json').write_text(json.dumps({'phase':'exporting_selected_submissions','completed_epochs':5},indent=2)); runs.commit()
    merged={}; submissions={}
    for selection,criterion in [('best_wer','best_wer_epoch'),('best_cer','best_cer_epoch')]:
        epoch=int(comparison[criterion])
        if epoch not in merged:
            exported=export.remote(epoch)
            merged[epoch]=score.remote(exported['tag'],0)
        submissions[selection]=package.remote(selection,epoch)
    runs.reload()
    comparison['merged_metrics']=merged; comparison['submissions']=submissions
    (REMOTE/'comparison.json').write_text(json.dumps(comparison,indent=2))
    (REMOTE/'workflow.json').write_text(json.dumps({'phase':'complete','completed_epochs':5,'submissions':submissions},indent=2)); runs.commit()
    return comparison


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=120,
              volumes={'/runs':runs})
def reserve_launch(retry=False):
    runs.reload(); REMOTE.mkdir(parents=True,exist_ok=True)
    path=REMOTE/'launch.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if not retry: return {'existing':previous}
        workflow=json.loads((REMOTE/'workflow.json').read_text()) if (REMOTE/'workflow.json').exists() else {}
        if workflow.get('phase') not in ('failed',): raise RuntimeError('Only a failed pre-training pipeline may retry')
        if previous.get('pipeline_call_id'):
            try: modal.FunctionCall.from_id(previous['pipeline_call_id']).get(timeout=0)
            except TimeoutError: raise RuntimeError('Pipeline is still live; refusing duplicate launch')
            except Exception: pass
            else: raise RuntimeError('Pipeline succeeded; use status or resume')
        path.unlink()
    with path.open('x') as stream: json.dump({'state':'reserved'},stream)
    runs.commit(); return {'reserved':True}


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=120, volumes={'/runs':runs})
def reserve_resume():
    runs.reload()
    workflow=json.loads((REMOTE/'workflow.json').read_text())
    if workflow.get('phase')!='training_failed':
        raise RuntimeError('Resume is only for a terminal training failure; automatic time slices resume themselves')
    for path,key in ((REMOTE/'training/active_call.json','function_call_id'),
                     (REMOTE/'training/continuation.json','function_call_id')):
        if path.exists():
            call_id=json.loads(path.read_text()).get(key)
            if not call_id: continue
            try: modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError: raise RuntimeError('A training call is live; refusing duplicate resume')
            except Exception: pass
    latest=json.loads((REMOTE/'training/latest.json').read_text())
    if latest['state']=='complete': raise RuntimeError('Training completed; inspect finalization instead')
    return {'checkpoint':latest,'resume_reserved':True}


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=180,volumes={'/runs':runs})
def handoff_baseline():
    runs.reload()
    latest=json.loads((REMOTE/'training/latest.json').read_text())
    progress=json.loads((REMOTE/'training/progress.json').read_text()) if (REMOTE/'training/progress.json').exists() else {}
    proof=json.loads((REMOTE/'eval_profile.json').read_text())
    if latest['step']!=0 or latest['state']!='baseline' or progress.get('step',0)!=0:
        raise RuntimeError('Only a pre-training step-zero baseline may hand off')
    if not proof['all_adapter_B_zero'] or not proof['identical_outputs_and_cap_flags']:
        raise RuntimeError('Exact baseline parity must be verified first')
    active=json.loads((REMOTE/'training/active_call.json').read_text())['function_call_id']
    call=modal.FunctionCall.from_id(active)
    call.cancel(terminate_containers=True)
    try: call.get(timeout=30)
    except TimeoutError: raise RuntimeError('Old call is still stopping; refusing overlapping trainers')
    except Exception: pass
    runs.reload()
    latest=json.loads((REMOTE/'training/latest.json').read_text())
    if latest['step']!=0: raise RuntimeError('Optimizer advanced during handoff; aborting')
    marker={'previous_call_id':active,'optimizer_step':0,'reason':'Parallelize parity-verified baseline evaluation',
            'checkpoint':latest,'proof':proof}
    (REMOTE/'training/baseline_handoff_authorized.json').write_text(json.dumps(marker,indent=2))
    (REMOTE/'workflow.json').write_text(json.dumps({'phase':'training_failed','reason':'controlled step-zero baseline handoff'},indent=2))
    runs.commit(); return marker


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=120,volumes={'/runs':runs})
def sync_handoff():
    runs.reload()
    workflow=json.loads((REMOTE/'workflow.json').read_text())
    if workflow.get('reason')!='controlled step-zero baseline handoff': return workflow
    active=json.loads((REMOTE/'training/active_call.json').read_text())['function_call_id']
    previous=json.loads((REMOTE/'training/baseline_handoff_authorized.json').read_text())['previous_call_id']
    if active==previous: raise RuntimeError('Replacement training has not started')
    progress=json.loads((REMOTE/'training/progress.json').read_text())
    if progress['step']<1: raise RuntimeError('Replacement optimizer has not advanced')
    workflow={'phase':'training','training_call_id':active,'epochs':5,'train_records':336075,
              'baseline_full_execution':'parallel L40S','verified_optimizer_step':progress['step']}
    (REMOTE/'workflow.json').write_text(json.dumps(workflow,indent=2)); runs.commit(); return workflow


@app.function(image=cpu_image, cpu=1, memory=4096, timeout=120, volumes={'/runs': runs})
def status():
    runs.reload()
    result = {}
    if REMOTE.exists():
        for path in REMOTE.rglob('*.json'):
            if path.name in ('launch.json','workflow.json','report.json','benchmark.json','latest.json',
                             'config.json','result.json','results.json','progress.json','comparison.json','smoke.json',
                             'decode_progress.json','evaluation_jobs.json','continuation.json','finalize_call.json') or path.name.startswith('epoch_'):
                result[str(path.relative_to(REMOTE))] = json.loads(path.read_text())
    return result or {'state': 'not_started'}


@app.function(image=cpu_image,cpu=1,memory=2048,timeout=120,volumes={'/runs':runs})
def reserve_finalize():
    """Retry packaging after completed training without replaying optimizer steps."""
    runs.reload()
    latest=json.loads((REMOTE/'training/latest.json').read_text())
    workflow=json.loads((REMOTE/'workflow.json').read_text())
    if latest.get('state')!='complete' or latest.get('completed_epochs')!=5:
        raise RuntimeError('All five training epochs must be complete')
    if workflow.get('phase')!='finalization_failed':
        raise RuntimeError('Only a failed finalization may be retried')
    previous=REMOTE/'finalize_call.json'
    if previous.exists():
        call_id=json.loads(previous.read_text()).get('function_call_id')
        if call_id:
            try: modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError: raise RuntimeError('Finalization is still live')
            except Exception: pass
    return {'completed_epochs':5,'finalization_retry_reserved':True}


@app.local_entrypoint()
def main(action: str = 'inspect'):
    if action == 'inspect':
        result = inspect_data.remote()
    elif action == 'audit':
        result = audit.remote()
    elif action == 'plan_audit':
        result = plan_audit.remote()
    elif action == 'benchmark':
        result = benchmark.remote()
    elif action == 'smoke':
        result = smoke.remote()
    elif action == 'eval_profile':
        result = eval_profile.remote()
    elif action in ('launch','retry'):
        reservation=reserve_launch.remote(action=='retry')
        if 'existing' in reservation:
            result=reservation
        else:
            call=pipeline.spawn()
            result={'pipeline_call_id':call.object_id,'state':'launched','epochs':5}
    elif action == 'status':
        result = status.remote()
    elif action == 'resume':
        reservation=reserve_resume.remote()
        call=fit.spawn()
        result={'function_call_id':call.object_id,'state':'resume_launched',**reservation}
    elif action == 'finalize':
        reservation=reserve_finalize.remote()
        call=finalize.spawn()
        result={'function_call_id':call.object_id,'state':'finalization_retry_launched',**reservation}
    elif action == 'handoff_baseline':
        reservation=handoff_baseline.remote()
        call=fit.spawn()
        result={'function_call_id':call.object_id,'state':'parallel_baseline_training_launched',**reservation}
    elif action == 'sync_handoff':
        result=sync_handoff.remote()
    else:
        raise ValueError(action)
    out = HERE / 'artifacts/cohere_lora'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{action}.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
