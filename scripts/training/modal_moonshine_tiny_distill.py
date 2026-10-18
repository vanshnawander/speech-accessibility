"""Queue a controlled Train-only distillation pilot after five supervised epochs."""
import json
from pathlib import Path
import time
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT=Path('/runs/experiments/moonshine_tiny_20261016_v1')
PILOT=ROOT/'distillation/student_pilot'
app=modal.App('sapc2-moonshine-tiny-distillation-pilot')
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


def sources(image):
    for name in ('moonshine_tiny_worker.py','moonshine_tiny_utils.py','moonshine_tiny_distill_worker.py'):
        image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
    for name in ('quick_dev_eval.py','glm_asr_nano_dev_worker.py'):
        image=image.add_local_file(HERE/'scripts/evaluation'/name,'/app/'+name)
    return image.add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')


image=sources(base.uv_pip_install('nvidia-ml-py==13.580.82').env({'CUBLAS_WORKSPACE_CONFIG':':4096:8'}))
score_image=sources(base.uv_pip_install('torchmetrics==1.8.2','lightning-utilities==0.15.2').apt_install('build-essential','git').run_commands(
    'git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
    'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
    'make -C /opt/SCTK config','make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
    'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1'))


@app.function(image=score_image,cpu=8,memory=16384,timeout=2*3600,volumes=volumes,max_containers=2)
def score(tag,limit):
    import moonshine_tiny_worker as worker
    import glm_asr_nano_dev_worker as official
    official.manifest_rows=worker.dev_rows
    worker.ROOT=PILOT; runs.reload(); return worker.score_dev(runs.commit,tag,limit)


@app.function(image=image,gpu='L4',cpu=12,memory=32768,timeout=4*3600,volumes=volumes,max_containers=1,retries=1)
def fit_pilot():
    from moonshine_tiny_distill_worker import train
    runs.reload(); tiny.reload(); return train(runs.commit,lambda tag,limit:score.spawn(tag,limit).object_id)


@app.function(image=image,gpu='L4',cpu=12,memory=32768,timeout=4*3600,volumes=volumes,max_containers=1,retries=1)
def decode_candidate(checkpoint):
    import moonshine_tiny_worker as worker
    runs.reload(); tiny.reload(); worker.ROOT=PILOT
    model,processor=worker.load_gpu_model(Path(checkpoint))
    worker.decode_dev(runs.commit,model,processor,Path(checkpoint),'candidate_full',0)
    return {'tag':'candidate_full','checkpoint':checkpoint}


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=1,memory=2048,
              timeout=24*3600,volumes={'/runs':runs},max_containers=1)
def pipeline():
    def record(value):
        PILOT.mkdir(parents=True,exist_ok=True)
        value={**value,'pipeline_call_id':modal.current_function_call_id()}
        pending=PILOT/'workflow.next'; pending.write_text(json.dumps(value,indent=2)); pending.replace(PILOT/'workflow.json'); runs.commit()
    runs.reload(); record({'phase':'waiting_for_supervised_full_dev_selection','gpu_when_needed':'L4'})
    for _ in range(2400):
        runs.reload()
        if (ROOT/'comparison.json').exists() and (ROOT/'distillation/teacher_pilot/report.json').exists(): break
        time.sleep(30)
    else: raise RuntimeError('Supervised selection wait budget exhausted')
    if (PILOT/'decision.json').exists(): return json.loads((PILOT/'decision.json').read_text())
    record({'phase':'distillation_pilot_training','gpu':'L4'})
    trained=fit_pilot.remote(); runs.reload(); jobs=trained['evaluation_jobs']
    for tag,job in jobs.items():
        try: modal.FunctionCall.from_id(job['score_call_id']).get()
        except Exception: score.remote(tag,job['limit'])
    runs.reload()
    baseline=json.loads((PILOT/'evaluations/parent_dev1000/sample_1000/results.json').read_text())
    candidates={name:json.loads((PILOT/'evaluations'/name/'sample_1000/results.json').read_text())
                for name in ('epoch_01_dev1000','epoch_02_dev1000')}
    best=min(candidates,key=lambda name:(candidates[name]['wer'],candidates[name]['cer'])); candidate=candidates[best]
    eligible=((candidate['wer']<=baseline['wer']-.001 and candidate['cer']<=baseline['cer']+.001)
              or (candidate['cer']<=baseline['cer']-.0005 and candidate['wer']<=baseline['wer']+.0005))
    result={'state':'pilot_complete','parent_dev1000':baseline,'candidates_dev1000':candidates,
            'sample_improvement_gate_passed':eligible,'best_candidate':best,'student_training':trained,
            'full_dev_improvement_verified':False,'dev_used_for_pseudo_labels':False}
    if eligible:
        record({'phase':'candidate_full_dev_verification','candidate':best})
        decode_candidate.remote(jobs[best]['checkpoint']); full=score.remote('candidate_full',0); runs.reload()
        parent=json.loads((ROOT/'comparison.json').read_text())
        parent_result=parent['full_dev'][parent['selected_epochs']['best_wer']]
        result['candidate_full_dev']=full
        result['full_dev_improvement_verified']=full['wer']<parent_result['wer'] and full['cer']<=parent_result['cer']
        result['candidate_checkpoint']=jobs[best]['checkpoint']
    pending=PILOT/'decision.next'; pending.write_text(json.dumps(result,indent=2)); pending.replace(PILOT/'decision.json')
    record({'phase':'complete','full_dev_improvement_verified':result['full_dev_improvement_verified']}); return result


@app.local_entrypoint()
def main():
    call=pipeline.spawn()
    result={'state':'pipeline_spawned','function_call_id':call.object_id,
            'purpose':'Train-only Cohere distillation pilot after supervised selection','gpu_when_needed':'L4'}
    out=HERE/'artifacts/moonshine_tiny'; out.mkdir(parents=True,exist_ok=True)
    (out/'distillation_launch.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
