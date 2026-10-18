"""CPU-only private Hugging Face backups of live Cohere checkpoints from Modal."""
import json
from pathlib import Path
import time
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
DEFAULT_REPO='vanshnawander/cohere-transcribe-sapc2-lora-20261014'
app=modal.App('sapc2-cohere-private-hf-backup')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
models=modal.Volume.from_name('sapc2-cohere-transcribe-model',create_if_missing=False)
volumes={'/runs':runs,'/model':models}
if modal.is_local():
    from huggingface_hub import get_token
    token=get_token()
    if not token: raise RuntimeError('An authenticated Hugging Face write token is required')
    hf_secret=modal.Secret.from_dict({'HF_TOKEN':token})
else:
    hf_secret=modal.Secret.from_dict({})
image=(modal.Image.debian_slim(python_version='3.12').uv_pip_install('huggingface-hub==1.28.0')
       .env({'PYTHONPATH':'/app','HF_HUB_DISABLE_PROGRESS_BARS':'1','HF_HUB_DISABLE_TELEMETRY':'1'})
       .add_local_file(HERE/'scripts/submission/cohere_hf_backup_worker.py','/app/cohere_hf_backup_worker.py')
       .add_local_dir(HERE/'submissions/track1/cohere_lora','/app/backup_assets/templates')
       .add_local_file(HERE/'scripts/submission/cohere_lora_package_worker.py','/app/backup_assets/cohere_lora_package_worker.py')
       .add_local_file(HERE/'scripts/training/cohere_lora_worker.py','/app/backup_assets/cohere_lora_worker.py')
       .add_local_file(HERE/'scripts/training/modal_cohere_lora.py','/app/backup_assets/modal_cohere_lora.py'))
local_packager=HERE/'scripts/submission/package_cohere_local.py'
if modal.is_local() and local_packager.is_file():
    image=image.add_local_file(local_packager,'/app/backup_assets/package_cohere_local.py')
local_finalizer=HERE/'scripts/submission/finalize_cohere_submissions.py'
if modal.is_local() and local_finalizer.is_file():
    image=image.add_local_file(local_finalizer,'/app/backup_assets/finalize_cohere_submissions.py')


@app.function(image=image,cpu=4,memory=16384,timeout=24*3600,volumes=volumes,
              secrets=[hf_secret],max_containers=1)
def backup(repo_id=DEFAULT_REPO):
    from cohere_hf_backup_worker import upload,BACKUP,write_json
    runs.reload(); models.reload()
    try: return upload(runs.commit,repo_id)
    except Exception as error:
        response=getattr(error,'response',None)
        status=getattr(response,'status_code',None)
        report={'state':'failed','repo_id':repo_id,'exception_type':type(error).__name__,'http_status':status,
                'error':'Private HF backup failed; source checkpoints remain intact on Modal'}
        write_json(BACKUP/'status.json',report); runs.commit()
        raise RuntimeError(json.dumps(report)) from None


@app.function(image=image,cpu=1,memory=2048,timeout=24*3600,volumes=volumes,max_containers=1)
def watch(repo_id=DEFAULT_REPO):
    import modal
    from cohere_hf_backup_worker import BACKUP,RUN,json_read,trigger_signature,write_json
    runs.reload(); BACKUP.mkdir(parents=True,exist_ok=True)
    write_json(BACKUP/'watch.json',{'state':'running','function_call_id':modal.current_function_call_id(),'repo_id':repo_id}); runs.commit()
    started=time.monotonic()
    while time.monotonic()-started<20*3600:
        runs.reload()
        report=json_read(BACKUP/'report.json') if (BACKUP/'report.json').exists() else {}
        signature=trigger_signature()
        if report.get('trigger_signature')!=signature:
            backup.remote(repo_id)
            runs.reload()
        workflow=json_read(RUN/'workflow.json')
        if workflow['phase']=='complete':
            write_json(BACKUP/'watch.json',{'state':'complete','repo_id':repo_id}); runs.commit(); return
        if workflow['phase'] in ('failed','training_failed','finalization_failed'):
            backup.remote(repo_id)
            write_json(BACKUP/'watch.json',{'state':'training_requires_attention','repo_id':repo_id}); runs.commit(); return
        # This is a background Modal worker, independent of the interactive agent.
        time.sleep(300)
    call=watch.spawn(repo_id)
    write_json(BACKUP/'watch.json',{'state':'continued','function_call_id':call.object_id,'repo_id':repo_id}); runs.commit()


@app.function(image=image,cpu=1,memory=2048,timeout=120,volumes=volumes)
def status():
    from cohere_hf_backup_worker import BACKUP,json_read
    runs.reload()
    return {path.name:json_read(path) for path in (BACKUP/'status.json',BACKUP/'report.json',BACKUP/'watch.json') if path.is_file()}


@app.function(image=image,cpu=1,memory=2048,timeout=120,volumes=volumes)
def reserve_watch():
    from cohere_hf_backup_worker import BACKUP,json_read
    runs.reload()
    path=BACKUP/'watch.json'
    if path.exists():
        previous=json_read(path)
        call_id=previous.get('function_call_id')
        if call_id:
            try: modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError: return {'existing':previous}
            except Exception: pass
    return {'reserved':True}


@app.local_entrypoint()
def main(action:str='backup',repo_id:str=DEFAULT_REPO):
    if action=='backup':
        result=backup.remote(repo_id)
    elif action=='watch':
        reservation=reserve_watch.remote()
        if 'existing' in reservation: result=reservation
        else:
            call=watch.spawn(repo_id)
            result={'state':'watch_launched','function_call_id':call.object_id,'repo_id':repo_id}
    elif action=='backup_watch':
        initial=backup.remote(repo_id)
        reservation=reserve_watch.remote()
        if 'existing' in reservation: result={'backup':initial,'watch':reservation}
        else:
            call=watch.spawn(repo_id)
            result={'backup':initial,'watch':{'state':'watch_launched','function_call_id':call.object_id,'repo_id':repo_id}}
    elif action=='status':
        result=status.remote()
    else: raise ValueError(action)
    directory=HERE/'artifacts/cohere_lora/huggingface'; directory.mkdir(parents=True,exist_ok=True)
    (directory/(action+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
