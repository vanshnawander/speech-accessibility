"""Isolated Moonshine Tiny experiment; CPU-only qualification, L4 training."""
import json
from pathlib import Path
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE=Path('/runs/experiments/moonshine_tiny_20261016_v1')
app=modal.App('sapc2-moonshine-tiny-20261016')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
tiny=modal.Volume.from_name('sapc2-moonshine-tiny-model',create_if_missing=True)
prepared=modal.Volume.from_name('sapc2-prepared',create_if_missing=False)
source=modal.Volume.from_name('research-release',create_if_missing=False)
volumes={'/runs':runs,'/tiny':tiny,'/prepared':prepared,'/source':source}
base_image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.9.1','transformers==4.57.6','optimum-onnx[onnxruntime]==0.1.0',
                       'onnxruntime==1.31.0','onnx==1.23.2','numpy==2.2.6','librosa==0.11.0',
                       'soundfile==0.13.1','sentencepiece==0.2.1','protobuf==6.33.5','safetensors==0.8.0')
       .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'}))


def with_sources(base):
    return (base.add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
       .add_local_file(HERE/'scripts/training/moonshine_tiny_utils.py','/app/moonshine_tiny_utils.py')
       .add_local_file(HERE/'scripts/training/moonshine_tiny_worker.py','/app/moonshine_tiny_worker.py')
       .add_local_file(HERE/'scripts/training/moonshine_tiny_input.py','/app/moonshine_tiny_input.py')
       .add_local_file(HERE/'scripts/evaluation/quick_dev_eval.py','/app/quick_dev_eval.py')
       .add_local_file(HERE/'scripts/evaluation/glm_asr_nano_dev_worker.py','/app/glm_asr_nano_dev_worker.py')
       .add_local_dir(HERE/'submissions/track2/moonshine_tiny','/app/tiny_submission'))


image=with_sources(base_image)
gpu_image=with_sources(base_image.uv_pip_install('nvidia-ml-py==13.580.82').env({'CUBLAS_WORKSPACE_CONFIG':':4096:8'}))
score_image=with_sources(base_image.uv_pip_install('torchmetrics==1.8.2','lightning-utilities==0.15.2').apt_install('build-essential','git').run_commands(
    'git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
    'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
    'make -C /opt/SCTK config','make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
    'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1'))


@app.function(image=image,cpu=12,memory=32768,timeout=4*3600,volumes=volumes,max_containers=1)
def bootstrap():
    from moonshine_tiny_worker import stage,export_onnx,write_json
    runs.reload(); tiny.reload()
    report=stage(lambda:(runs.commit(),tiny.commit()))
    exported=export_onnx(runs.commit)
    result={'stage':report,'export':exported}
    write_json(REMOTE/'bootstrap.json',result); runs.commit(); return result


@app.function(image=image,cpu=4,memory=16384,timeout=6*3600,volumes=volumes,max_containers=1)
def cpu_benchmark(count=100):
    from moonshine_tiny_worker import cpu_probe
    runs.reload(); tiny.reload(); return cpu_probe(runs.commit,count=count)


@app.function(image=gpu_image,gpu='L4',cpu=16,memory=65536,timeout=3*3600,volumes=volumes,max_containers=1)
def gpu_benchmark():
    from moonshine_tiny_worker import benchmark_gpu
    runs.reload(); tiny.reload(); return benchmark_gpu(runs.commit)


@app.function(image=gpu_image,gpu='L4',cpu=12,memory=65536,timeout=3600,volumes=volumes,max_containers=1)
def smoke():
    from moonshine_tiny_worker import recovery_smoke
    runs.reload(); tiny.reload(); return recovery_smoke(runs.commit)


@app.function(image=image,cpu=16,memory=32768,timeout=1800,volumes=volumes,max_containers=1)
def input_preflight():
    import moonshine_tiny_worker as worker
    from moonshine_tiny_input import preflight
    runs.reload(); tiny.reload(); return preflight(worker,runs.commit)


@app.function(image=score_image,cpu=8,memory=16384,timeout=2*3600,volumes=volumes,max_containers=2)
def score(tag,limit=0):
    import moonshine_tiny_worker as worker
    import glm_asr_nano_dev_worker as official
    # Reuse the decoding sample, rather than the generic scorer's different hash.
    official.manifest_rows=worker.dev_rows
    runs.reload(); return worker.score_dev(runs.commit,tag,limit)


@app.function(image=gpu_image,gpu='L4',cpu=16,memory=65536,timeout=24*3600,
              volumes=volumes,max_containers=1,retries=2)
def fit():
    import moonshine_tiny_worker as worker
    from moonshine_tiny_input import install
    from moonshine_tiny_worker import run_training,write_json
    runs.reload(); tiny.reload()
    checked=json.loads((REMOTE/'input_preflight.json').read_text())
    if (not checked['all_input_tensors_bitwise_equal']
            or checked['worker_sha256']!=worker.digest('/app/moonshine_tiny_input.py')):
        raise RuntimeError('Input concurrency requires bitwise tensor equivalence')
    install(worker,runs.commit)
    write_json(REMOTE/'workflow.json',{'phase':'training','training_call_id':modal.current_function_call_id(),
                                      'epochs':5,'model_parameters':27092736,'train_records':336075})
    runs.commit()
    try:
        result=run_training(runs.commit,lambda tag,limit:score.spawn(tag,limit).object_id)
        if result['state']=='time_slice':
            call=fit.spawn(); write_json(REMOTE/'continuation.json',{'function_call_id':call.object_id}); runs.commit()
        elif result['state']=='complete':
            call=finalize.spawn(); write_json(REMOTE/'finalize_call.json',{'function_call_id':call.object_id}); runs.commit()
        return result
    except Exception as error:
        write_json(REMOTE/'workflow.json',{'phase':'training_failed','error':repr(error)}); runs.commit(); raise


@app.function(image=image,cpu=8,memory=32768,timeout=24*3600,volumes=volumes,max_containers=1)
def finalize():
    from moonshine_tiny_worker import write_json,export_onnx
    runs.reload(); tiny.reload()
    write_json(REMOTE/'workflow.json',{'phase':'waiting_for_official_scores','completed_epochs':5}); runs.commit()
    jobs=json.loads((REMOTE/'evaluation_jobs.json').read_text())
    for tag,job in jobs.items():
        try: modal.FunctionCall.from_id(job['score_call_id']).get()
        except Exception: score.remote(tag,job['limit'])
    runs.reload()
    candidates={}
    for epoch in range(6):
        tag='baseline_full' if epoch==0 else f'epoch_{epoch:02d}_full'
        result=json.loads((REMOTE/'evaluations'/tag/'full/results.json').read_text())
        if result['records']!=47929: raise RuntimeError('All full-Dev scores are required')
        candidates[str(epoch)]=result
    choices={f'best_{metric}':min(candidates,key=lambda e:(candidates[e][metric],candidates[e]['cer' if metric=='wer' else 'wer']))
             for metric in ('wer','cer')}
    comparison={'full_dev':candidates,'selected_epochs':choices,'scoring':'official SCTK on all 47,929 Dev recordings'}
    write_json(REMOTE/'comparison.json',comparison)
    write_json(REMOTE/'workflow.json',{'phase':'exporting_selected_cpu_models','completed_epochs':5}); runs.commit()
    exports={}
    for selection,epoch in choices.items():
        if epoch in exports: continue
        tag='baseline_full' if epoch=='0' else f'epoch_{int(epoch):02d}_full'
        snapshot=Path(jobs[tag]['snapshot'])
        label=f'epoch_{int(epoch):02d}'
        exported=export_onnx(runs.commit,snapshot,label)
        exports[epoch]={'export':exported,'tag':label,
                        'cpu_validation':'delegated to extracted-ZIP four-core full-Dev qualification',
                        'naive_int8_rejected_by_baseline_probe':True}
    comparison['cpu_exports']=exports
    write_json(REMOTE/'comparison.json',comparison)
    write_json(REMOTE/'workflow.json',{'phase':'cpu_exports_ready_for_full_deadline_qualification',
                                      'completed_epochs':5,'selected_epochs':choices,
                                      'deadline_seconds':15000,'full_cpu_deadline_passed':False})
    runs.commit(); return comparison


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=1,memory=2048,timeout=120,volumes={'/runs':runs})
def reserve_launch(resume=False):
    runs.reload()
    if resume:
        workflow=json.loads((REMOTE/'workflow.json').read_text())
        if workflow.get('phase') not in ('training_failed','device_handoff','input_handoff'):
            raise RuntimeError('Only a terminal failure or explicit device handoff may resume')
        if workflow.get('phase')=='device_handoff':
            benchmark=json.loads((REMOTE/'gpu_benchmark.json').read_text())
            checked=json.loads((REMOTE/'smoke/report.json').read_text())
            if (benchmark['state']!='complete' or not benchmark.get('gpu','').endswith(' L4')
                    or not checked['exact_optimizer_rng_weights_replay'] or not checked.get('gpu','').endswith(' L4')):
                raise RuntimeError('L4 batch and exact-recovery tests must pass before migration')
        latest=json.loads((REMOTE/'training/human/latest.json').read_text())
        if latest['state']=='complete': raise RuntimeError('Training is already complete')
    else:
        if (REMOTE/'launch.json').exists(): return {'existing':json.loads((REMOTE/'launch.json').read_text())}
        benchmark=json.loads((REMOTE/'gpu_benchmark.json').read_text())
        smoke_result=json.loads((REMOTE/'smoke/report.json').read_text())
        audit=json.loads((REMOTE/'data/report.json').read_text())
        if (benchmark['state']!='complete' or not smoke_result['exact_optimizer_rng_weights_replay']
                or audit['records']!=336075 or audit['excluded_records']!=0):
            raise RuntimeError('Data, GPU benchmark and recovery checks must pass')
        record={'state':'reserved','epochs':5,'train_records':336075,'model_parameters':27092736}
        (REMOTE/'launch.json').write_text(json.dumps(record)); runs.commit()
    return {'reserved':True}


@app.function(image=image,cpu=2,memory=4096,timeout=180,volumes=volumes)
def prepare_l4():
    import torch
    import shutil
    from moonshine_tiny_worker import digest,write_json,MODEL
    runs.reload(); tiny.reload()
    directory=REMOTE/'training/human'
    previous=json.loads((directory/'config.json').read_text())
    latest=json.loads((directory/'latest.json').read_text())
    workflow=json.loads((REMOTE/'workflow.json').read_text())
    if latest['step']!=0 or latest['epoch_index']!=0 or latest['cursor']!=0:
        raise RuntimeError('This handoff is permitted only before the first optimizer update')
    call_id=workflow.get('training_call_id')
    if call_id:
        try: modal.FunctionCall.from_id(call_id).get(timeout=0)
        except TimeoutError: raise RuntimeError('Previous trainer is still running')
        except Exception: pass
    checkpoint=directory/latest['checkpoint']
    saved=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
    if saved['optimizer']['state'] or saved['step']!=0:
        raise RuntimeError('Optimizer state is not empty')
    if digest(checkpoint/'model.safetensors')!=digest(MODEL/'model.safetensors'):
        raise RuntimeError('Step-zero weights differ from the pinned initial model')
    for source_name,target_name in [('gpu_benchmark.json','gpu_benchmark_l40s.json'),('smoke/report.json','smoke/report_l40s.json')]:
        src=REMOTE/source_name; target=REMOTE/target_name
        if src.exists() and not target.exists(): shutil.copy2(src,target)
    result={'previous_gpu':'L40S','new_gpu':'L4','optimizer_step':0,'empty_optimizer_verified':True,
            'previous_worker_sha256':previous['worker_sha256'],
            'new_worker_sha256':digest('/app/moonshine_tiny_worker.py'),
            'weights_sha256':latest['weights_sha256'],'previous_call_id':call_id,
            'reason':'User requested a smaller GPU after low measured inference utilization',
            'preserved':'all committed baseline predictions and exact model/optimizer/RNG state'}
    write_json(REMOTE/'l4_handoff.json',result)
    write_json(REMOTE/'workflow.json',{'phase':'device_handoff','next_gpu':'L4','optimizer_step':0})
    runs.commit(); return result


@app.function(image=image,cpu=2,memory=4096,timeout=180,volumes=volumes,max_containers=1)
def prepare_input_handoff():
    from moonshine_tiny_worker import digest,write_json
    runs.reload()
    workflow=json.loads((REMOTE/'workflow.json').read_text())
    call_id=workflow.get('training_call_id')
    if not call_id: raise RuntimeError('A previous training call is required')
    try: modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError: raise RuntimeError('Previous trainer is still running')
    except Exception: pass
    directory=REMOTE/'training/human'; latest=json.loads((directory/'latest.json').read_text())
    checked=json.loads((REMOTE/'input_preflight.json').read_text())
    if (not checked['all_input_tensors_bitwise_equal'] or latest['step']<100
            or checked['worker_sha256']!=digest('/app/moonshine_tiny_input.py')):
        raise RuntimeError('Require a committed optimizer checkpoint and verified input tensors')
    checkpoint=directory/latest['checkpoint']
    for filename,key in [('model.safetensors','weights_sha256'),('trainer.pt','trainer_sha256')]:
        if digest(checkpoint/filename)!=latest[key]: raise RuntimeError('Recovery file changed')
    result={'previous_call_id':call_id,'resume_step':latest['step'],'epoch_index':latest['epoch_index'],
            'cursor':latest['cursor'],'weights_sha256':latest['weights_sha256'],
            'trainer_sha256':latest['trainer_sha256'],'input_preflight':checked,
            'gpu':'L4','previous_read_workers':12,'new_read_workers':128,
            'reason':'Cold WAV I/O starved the GPU; concurrency changes preserve bitwise input tensors'}
    write_json(REMOTE/'input_handoff.json',result)
    write_json(REMOTE/'workflow.json',{'phase':'input_handoff','resume_step':latest['step'],'gpu':'L4'})
    runs.commit(); return result


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=1,memory=2048,timeout=120,volumes={'/runs':runs})
def status():
    runs.reload()
    names=('bootstrap.json','workflow.json','report.json','latest.json','progress.json','cpu_probe.json','launch.json','gpu_benchmark.json','comparison.json')
    return {str(p.relative_to(REMOTE)):json.loads(p.read_text()) for p in REMOTE.rglob('*.json') if p.name in names}


@app.local_entrypoint()
def main(action:str='bootstrap',count:int=100):
    if action=='bootstrap': result=bootstrap.remote()
    elif action=='cpu_benchmark': result=cpu_benchmark.remote(count)
    elif action=='gpu_benchmark': result=gpu_benchmark.remote()
    elif action=='smoke': result=smoke.remote()
    elif action=='input_preflight': result=input_preflight.remote()
    elif action=='prepare_l4': result=prepare_l4.remote()
    elif action=='prepare_input_handoff': result=prepare_input_handoff.remote()
    elif action in ('launch','resume'):
        reservation=reserve_launch.remote(action=='resume')
        if 'existing' in reservation: result=reservation
        else:
            call=fit.spawn()
            result={'state':'training_launched','function_call_id':call.object_id,'epochs':5,'parameters':27092736}
    elif action=='status': result=status.remote()
    else: raise ValueError(action)
    out=HERE/'artifacts/moonshine_tiny'; out.mkdir(parents=True,exist_ok=True)
    (out/(action+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
