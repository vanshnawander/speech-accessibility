"""Repair sample scoring, select Tiny checkpoints, and qualify the ZIP on four CPUs."""
import json
import os
from pathlib import Path
import subprocess
import time
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE=Path('/runs/experiments/moonshine_tiny_20261016_v1')
app=modal.App('sapc2-moonshine-tiny-cpu-qualification')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
tiny=modal.Volume.from_name('sapc2-moonshine-tiny-model',create_if_missing=False)
prepared=modal.Volume.from_name('sapc2-prepared',create_if_missing=False)
source=modal.Volume.from_name('research-release',create_if_missing=False)
volumes={'/runs':runs,'/tiny':tiny,'/prepared':prepared,'/source':source}
base=(modal.Image.debian_slim(python_version='3.12')
      .uv_pip_install('torch==2.9.1','transformers==4.57.6','optimum-onnx[onnxruntime]==0.1.0',
                     'onnxruntime==1.31.0','onnx==1.23.2','numpy==2.2.6','librosa==0.11.0',
                     'soundfile==0.13.1','sentencepiece==0.2.1','protobuf==6.33.5','safetensors==0.8.0')
      .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'}))


def sources(base_image):
    for name in ('moonshine_tiny_worker.py','moonshine_tiny_utils.py'):
        base_image=base_image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
    for name in ('glm_asr_nano_dev_worker.py','quick_dev_eval.py'):
        base_image=base_image.add_local_file(HERE/'scripts/evaluation'/name,'/app/'+name)
    return (base_image.add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
            .add_local_dir(HERE/'submissions/track2/moonshine_tiny','/app/tiny_submission'))


image=sources(base)
score_image=sources(base.uv_pip_install('torchmetrics==1.8.2','lightning-utilities==0.15.2').apt_install('build-essential','git').run_commands(
    'git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
    'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
    'make -C /opt/SCTK config','make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
    'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1'))


@app.function(image=score_image,cpu=8,memory=16384,timeout=2*3600,volumes=volumes,max_containers=2)
def score(tag,limit=0,qualification=False):
    import moonshine_tiny_worker as worker
    import glm_asr_nano_dev_worker as official
    runs.reload(); official.manifest_rows=worker.dev_rows
    if qualification:
        official.MODEL_ID=worker.MODEL_ID; official.OUT_ROOT=REMOTE/'cpu_qualification/accuracy'
        return official.score(runs.commit,0)
    return worker.score_dev(runs.commit,tag,limit)


@app.function(image=image,cpu=4,memory=16384,timeout=2*3600,volumes=volumes,max_containers=1)
def export(checkpoint,tag):
    import moonshine_tiny_worker as worker
    runs.reload(); tiny.reload(); return worker.export_onnx(runs.commit,Path(checkpoint),tag)


runtime=(modal.Image.from_registry(
    'xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406',
    add_python='3.11')
    .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','CUDA_VISIBLE_DEVICES':'',
          'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'})
    .add_local_file(HERE/'scripts/evaluation/moonshine_tiny_cpu_worker.py','/app/moonshine_tiny_cpu_worker.py')
    .add_local_file(HERE/'scripts/evaluation/local_moonshine_track2_latency.py','/app/local_moonshine_track2_latency.py')
    .add_local_file(HERE/'scripts/evaluation/quick_dev_eval.py','/app/quick_dev_eval.py')
    .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
    .add_local_dir(HERE/'submissions/track2/moonshine_tiny','/app/tiny_submission'))


@app.function(image=runtime,cpu=4,memory=16384,timeout=6*3600,
              volumes=volumes,max_containers=1)
def qualify(exported,provenance):
    from moonshine_tiny_cpu_worker import build_package,write_json,digest
    runs.reload(); tiny.reload()
    out=REMOTE/'cpu_qualification'; out.mkdir(exist_ok=True)
    if (out/'report.json').exists(): return json.loads((out/'report.json').read_text())
    package=build_package(Path(exported['fp32']),out,provenance)
    for name,sha in exported['files'].items():
        if name.startswith('fp32/') and digest(Path(package['extracted'])/'checkpoint'/name[5:])!=sha:
            raise RuntimeError('Packaged weights differ from audited ONNX export')
    write_json(out/'workflow.json',{'phase':'setup','zip_sha256':package['zip_sha256'],'cpu_cores':4}); runs.commit()
    start=time.monotonic(); log=out/'qualification.log'
    with log.open('a') as stream:
        subprocess.run(['bash',str(Path(package['extracted'])/'setup.sh')],check=True,
                       stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
        setup_seconds=time.monotonic()-start; remaining=15000-setup_seconds
        accuracy=out/'accuracy/full'; accuracy.mkdir(parents=True,exist_ok=True)
        write_json(accuracy/'config.json',{'model':'moonshine-ai/moonshine-tiny','cpu_cores':4,
                   'zip_sha256':package['zip_sha256'],'provenance':provenance,'partial_interval_seconds':2})
        cmd=['/opt/sapc_moonshine_tiny/bin/python','/app/moonshine_tiny_cpu_worker.py',
             package['extracted'],str(accuracy),str(remaining)]
        process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            last_commit=time.monotonic()
            while process.poll() is None:
                if time.monotonic()-start>15000:
                    raise TimeoutError('Actual setup + both CPU passes exceeded 15,000 seconds')
                if time.monotonic()-last_commit>60: runs.commit(); last_commit=time.monotonic()
                time.sleep(5)
            if process.returncode: raise RuntimeError(f'Extracted ZIP inference failed, exit {process.returncode}; inspect {log}')
        except BaseException:
            import signal
            os.killpg(process.pid,signal.SIGKILL); process.wait(); runs.commit(); raise
    inference_end=time.monotonic(); measured=json.loads((accuracy/'timing.json').read_text())
    elapsed=inference_end-start
    result={'state':'cpu_inference_qualified' if elapsed<=15000 else 'deadline_failed',
            'setup_seconds':setup_seconds,'setup_and_both_passes_seconds':elapsed,
            'deadline_seconds':15000,'deadline_passed':elapsed<=15000,
            'cpu_cores':4,'threads_per_worker':1,'gpu_used':False,'package':package,
            'timing':measured,'scoring_in_deadline':False,
            'competition_runtime_digest':'sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406'}
    write_json(out/'report.json',result); runs.commit(); return result


@app.function(image=runtime,cpu=4,memory=16384,timeout=1800,volumes=volumes,max_containers=1)
def smoke():
    from moonshine_tiny_cpu_worker import build_package,write_json
    runs.reload(); tiny.reload(); out=REMOTE/'cpu_package_smoke'
    exported=json.loads((REMOTE/'exports/baseline/report.json').read_text())
    package=build_package(Path(exported['fp32']),out,{'purpose':'baseline CPU package preflight',
                          'source_weights_sha256':exported['source_weights_sha256']})
    with (out/'smoke.log').open('w') as stream:
        subprocess.run(['bash',str(Path(package['extracted'])/'setup.sh')],check=True,
                       stdout=stream,stderr=subprocess.STDOUT,timeout=1200)
        subprocess.run(['/opt/sapc_moonshine_tiny/bin/python','/app/moonshine_tiny_cpu_worker.py',
                        '--smoke',package['extracted'],str(out)],check=True,
                       stdout=stream,stderr=subprocess.STDOUT,timeout=500)
    report={'package':package,'inference':json.loads((out/'smoke.json').read_text())}
    write_json(out/'report.json',report); runs.commit(); return report


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=1,memory=2048,
              timeout=24*3600,volumes={'/runs':runs},max_containers=1)
def pipeline():
    def write(path,obj):
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.name=='workflow.json': obj={**obj,'pipeline_call_id':modal.current_function_call_id()}
        pending=path.with_suffix('.next'); pending.write_text(json.dumps(obj,indent=2)); pending.replace(path); runs.commit()
    out=REMOTE/'cpu_qualification'; runs.reload()
    write(out/'workflow.json',{'phase':'monitoring_supervised_training_and_scoring','gpu_used':False})
    # The already-running trainer's scorer used another sample hash. Repair each
    # finished evaluation using exactly the IDs selected by its decoding worker.
    for _ in range(2400):
        runs.reload()
        jobs_path=REMOTE/'evaluation_jobs.json'
        jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
        for config in (REMOTE/'evaluations').glob('*/*/config.json'):
            folder=config.parent
            if not (folder/'segments.jsonl').exists() or (folder/'results.json').exists(): continue
            tag=folder.parent.name; limit=0 if folder.name=='full' else int(folder.name.removeprefix('sample_'))
            if tag in jobs:
                try:
                    modal.FunctionCall.from_id(jobs[tag]['score_call_id']).get(timeout=0)
                    continue  # A successful scorer may just be committing its result.
                except TimeoutError: continue
                except Exception: pass  # Repair a terminal failed scorer only.
            elif time.time()-config.stat().st_mtime<90:
                continue  # Allow the trainer to register its score job first.
            score.remote(tag,limit)
        runs.reload(); latest=REMOTE/'training/human/latest.json'
        if latest.exists() and json.loads(latest.read_text())['state']=='complete': break
        time.sleep(30)
    else: raise RuntimeError('Supervised training wait budget exhausted')
    candidates={}
    for epoch in range(6):
        tag='baseline_full' if not epoch else f'epoch_{epoch:02d}_full'
        result=REMOTE/'evaluations'/tag/'full/results.json'
        if not result.exists(): score.remote(tag,0); runs.reload()
        candidates[str(epoch)]=json.loads(result.read_text())
        if candidates[str(epoch)]['records']!=47929: raise RuntimeError('Incomplete full Dev')
    choices={f'best_{metric}':min(candidates,key=lambda e:(candidates[e][metric],candidates[e]['cer' if metric=='wer' else 'wer']))
             for metric in ('wer','cer')}
    comparison={'full_dev':candidates,'selected_epochs':choices,'scoring':'official SCTK on all 47,929 Dev recordings'}
    previous=REMOTE/'comparison.json'
    if previous.exists():
        saved=json.loads(previous.read_text())
        if saved['selected_epochs']!=choices: raise RuntimeError('Checkpoint selections disagree')
        comparison=saved
    else: write(previous,comparison)
    jobs=json.loads((REMOTE/'evaluation_jobs.json').read_text()); epoch=choices['best_wer']
    tag='baseline_full' if epoch=='0' else f'epoch_{int(epoch):02d}_full'
    checkpoint=jobs[tag]['snapshot']; label=f'epoch_{int(epoch):02d}'
    write(out/'workflow.json',{'phase':'waiting_for_controlled_distillation_decision','gpu_used':False})
    decision_path=REMOTE/'distillation/student_pilot/decision.json'
    for _ in range(480):
        runs.reload()
        if decision_path.exists(): break
        time.sleep(30)
    else: raise RuntimeError('Distillation comparison wait budget exhausted')
    decision=json.loads(decision_path.read_text())
    if decision['full_dev_improvement_verified']:
        checkpoint=decision['candidate_checkpoint']; label='distilled_best'
    provenance={'selected_checkpoint':checkpoint,'export_tag':label,'full_dev_supervised_selection':comparison,
                'distillation_full_dev_improvement_verified':decision['full_dev_improvement_verified'],
                'selection_metric':'WER, with CER required not to regress for distillation'}
    export_report=REMOTE/'exports'/label/'report.json'
    if not decision['full_dev_improvement_verified']:
        # Let the native finalizer finish its export; never write the same ONNX
        # files concurrently from two independent Modal functions.
        for _ in range(720):
            runs.reload()
            if export_report.exists(): break
            final_call=REMOTE/'finalize_call.json'
            if final_call.exists():
                try: modal.FunctionCall.from_id(json.loads(final_call.read_text())['function_call_id']).get(timeout=0)
                except TimeoutError: time.sleep(10); continue
                except Exception: break
                break
            time.sleep(10)
        else: raise RuntimeError('Native checkpoint export wait budget exhausted')
    runs.reload()
    exported=json.loads(export_report.read_text()) if export_report.exists() else export.remote(checkpoint,label)
    report=qualify.remote(exported,provenance)
    if report['deadline_passed']:
        report['official_full_cpu_dev_metrics']=score.remote('',0,True)
        report['state']='qualified_and_scored'; write(out/'report.json',report)
    write(out/'workflow.json',{'phase':report['state'],'deadline_passed':report['deadline_passed']})
    return report


@app.local_entrypoint()
def main(action:str='pipeline'):
    if action=='smoke': result=smoke.remote()
    elif action=='pipeline':
        call=pipeline.spawn()
        result={'state':'pipeline_spawned','function_call_id':call.object_id,
                'purpose':'Four-core full-Dev extracted-ZIP deadline qualification','gpu_used':False}
    else: raise ValueError(action)
    out=HERE/'artifacts/moonshine_tiny'; out.mkdir(parents=True,exist_ok=True)
    (out/('cpu_package_smoke.json' if action=='smoke' else 'cpu_qualification_launch.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
