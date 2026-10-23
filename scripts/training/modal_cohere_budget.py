"""Cohere-only, bounded continuation plus matched scoring and private HF backup."""
import json
from pathlib import Path
import modal
ROOT=Path('/runs/experiments/cohere_budget_20261021')
HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app=modal.App('sapc2-cohere-budget-pilot-20261021')
runs=modal.Volume.from_name('sapc2-training-runs')
volumes={'/runs':runs,'/prepared':modal.Volume.from_name('sapc2-prepared'),'/source':modal.Volume.from_name('research-release'),'/model':modal.Volume.from_name('sapc2-cohere-transcribe-model'),'/tiny':modal.Volume.from_name('sapc2-moonshine-tiny-model')}
cpu_image=modal.Image.debian_slim(python_version='3.12')
if modal.is_local():
    from modal_asr_balanced import cohere_image as base,hf_secret,runtime_secret
    gpu_image=base.add_local_file(HERE/'scripts/training/cohere_budget_worker.py','/app/cohere_budget_worker.py')
    publish_image=cpu_image.uv_pip_install('huggingface-hub==1.28.0')
else:
    gpu_image=publish_image=cpu_image;hf_secret=runtime_secret=modal.Secret.from_dict({})

@app.function(image=gpu_image,gpu='L40S',cpu=8,memory=65536,timeout=2*3600,volumes=volumes,secrets=[runtime_secret],max_containers=1,scaledown_window=2)
def fit():
    import torch
    from cohere_budget_worker import run
    runs.reload();torch.linalg.eigh(torch.eye(2,device='cuda'));torch.cuda.synchronize();torch.cuda.empty_cache()
    return run(runs.commit,lambda tag:score.spawn(tag).object_id)

@app.function(image=gpu_image,cpu=4,memory=8192,timeout=1200,volumes=volumes,max_containers=1)
def score(tag):
    import glm_asr_nano_dev_worker as official
    runs.reload();official.OUT_ROOT=ROOT/'cohere/evaluations'/tag;official.MODEL_ID='CohereLabs/cohere-transcribe-03-2026'
    return official.score(runs.commit,1000)

@app.function(image=cpu_image,cpu=.125,memory=512,timeout=3*3600,volumes={'/runs':runs},max_containers=1)
def orchestrate(app_id):
    import time
    runs.reload();control=json.loads((ROOT/'budget_control.json').read_text())
    if time.time()>control['hard_stop_unix']-35*60:raise RuntimeError('Too little authorized budget window to start a GPU pilot')
    control['cohere_app_ids']=list(dict.fromkeys(control['cohere_app_ids']+[app_id]));(ROOT/'budget_control.json').write_text(json.dumps(control,indent=2));runs.commit()
    old=Path('/runs/experiments/asr_balanced_fast_rl_20261021_v2/cohere')
    while True:
        runs.reload();latest=json.loads((old/'latest.json').read_text());progress=json.loads((old/'progress.json').read_text());launch=json.loads((old/'launch.json').read_text())
        terminal=False;call=modal.FunctionCall.from_id(launch['training_call_id'])
        try:call.get(timeout=0);terminal=True
        except TimeoutError:pass
        except Exception:terminal=True
        if terminal or (latest['step']>=1900 and progress['step']-latest['step']<=2):
            if not terminal:call.cancel(terminate_containers=True)
            break
        if time.time()>control['hard_stop_unix']-70*60:
            call.cancel(terminate_containers=True);break
        time.sleep(10)
    source={**latest,'checkpoint':str(old/latest['checkpoint']),'source_run':str(old),'note':'Committed checkpoint from partial balanced SFT; full epoch not completed due to user budget.'}
    (ROOT/'source.json').write_text(json.dumps(source,indent=2));runs.commit()
    call=fit.spawn();(ROOT/'pilot_launch.json').write_text(json.dumps({'function_call_id':call.object_id,'app_id':app_id,'source':source},indent=2));runs.commit()
    result=call.get();metrics={}
    for tag,job in result['evaluation_jobs'].items():
        metrics[tag]=modal.FunctionCall.from_id(job['score_call_id']).get()
        if metrics[tag]['records']!=1000:raise RuntimeError('Incomplete matched score')
    start=metrics['budget_start_dev1000'];final=metrics['budget_final_dev1000']
    best_wer='budget_final_dev1000' if final['wer']<start['wer'] else 'budget_start_dev1000'
    best_cer='budget_final_dev1000' if final['cer']<start['cer'] else 'budget_start_dev1000'
    record={'state':'scored','training':result,'metrics':metrics,'best_wer':best_wer,'best_cer':best_cer}
    (ROOT/'comparison.json').write_text(json.dumps(record,indent=2));runs.commit()
    call=publish.spawn(record);(ROOT/'publish_launch.json').write_text(json.dumps({'function_call_id':call.object_id}));runs.commit();return record

@app.function(image=publish_image,cpu=.5,memory=4096,timeout=1800,volumes={'/runs':runs},secrets=[hf_secret],max_containers=1)
def publish(record):
    from huggingface_hub import HfApi
    runs.reload();api=HfApi();repo='vanshnawander/sapc2-asr-best-checkpoints-20261019';saved={}
    if not api.repo_info(repo,repo_type='model').private:raise RuntimeError('Existing checkpoint archive must remain private')
    for tag in sorted({record['best_wer'],record['best_cer']}):
        path=record['training']['evaluation_jobs'][tag]['checkpoint'];prefix='cohere_soap_budget_20261021/'+tag
        commit=api.upload_folder(repo_id=repo,folder_path=path,path_in_repo=prefix,ignore_patterns=['trainer.pt','*.next'],commit_message='Preserve selected budget-limited full SOAP/RL Cohere checkpoint')
        saved[tag]={'repo':repo,'path':prefix,'commit':str(commit.oid)}
    record['hf_saved']=saved;(ROOT/'comparison.json').write_text(json.dumps(record,indent=2));runs.commit()
    api.upload_file(repo_id=repo,path_or_fileobj=(ROOT/'comparison.json').read_bytes(),path_in_repo='cohere_soap_budget_20261021/comparison.json',commit_message='Save matched Dev1000 selection and budget-limited training provenance')
    return {'state':'private_hf_backup_complete','selected':saved}

@app.local_entrypoint()
def main():
    call=orchestrate.spawn(app.app_id)
    out=HERE/'artifacts/asr_balanced_fast_rl_20261021/budget';out.mkdir(exist_ok=True)
    record={'app_id':app.app_id,'orchestrator_call_id':call.object_id};(out/'pilot_launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
