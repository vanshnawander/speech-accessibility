"""Private HF checkpoint backup from Modal, without transferring weights to the host."""
from datetime import datetime,timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

RUN=Path('/runs/experiments/cohere_lora_20261014_v1')
BASE=Path('/model/cohere-transcribe-03-2026')
BACKUP=Path('/runs/hf_backups/cohere_lora_20261014_v1')
BASE_ID='CohereLabs/cohere-transcribe-03-2026'
BASE_REVISION='d552dadc2922ba6f6c1f994f8db904d52dcaf942'


def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def json_read(path):
    for attempt in range(5):
        try: return json.loads(path.read_text())
        except (json.JSONDecodeError,FileNotFoundError):
            if attempt==4: raise
            time.sleep(.2)


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.next'); pending.write_text(json.dumps(value,indent=2)+'\n'); pending.replace(path)


def link_or_copy(source,target):
    """Modal volumes can reject hard links even within the same mount."""
    try: os.link(source,target)
    except OSError as error:
        if error.errno not in (errno.EXDEV,errno.EOPNOTSUPP,errno.ENOSYS,errno.EPERM): raise
        pending=target.with_name(target.name+'.next')
        shutil.copy2(source,pending); pending.replace(target)


def pin_directory(source,destination):
    """Hard-link immutable checkpoint files before the trainer prunes their original names."""
    if destination.exists(): return
    pending=destination.with_name(destination.name+'.next')
    if pending.exists(): shutil.rmtree(pending)
    pending.mkdir(parents=True)
    for path in source.rglob('*'):
        if not path.is_file(): continue
        if path.is_symlink(): raise RuntimeError('Checkpoint symlinks are not allowed')
        relative=path.relative_to(source)
        if relative.name not in ('trainer.pt','adapter_model.safetensors','adapter_config.json','README.md'):
            continue
        target=pending/relative; target.parent.mkdir(parents=True,exist_ok=True)
        link_or_copy(path,target)
    destination.parent.mkdir(parents=True,exist_ok=True); pending.rename(destination)


def checkpoint_sources():
    snapshots={}
    for path in (RUN/'evaluations').glob('*/snapshot.json'):
        value=json_read(path); source=Path(value['snapshot'])
        if not source.is_relative_to(RUN/'snapshots'):
            raise RuntimeError('Unexpected evaluation checkpoint path')
        if (source/'adapter_model.safetensors').is_file() and (source/'adapter_config.json').is_file():
            key=str(source.relative_to(RUN)); snapshots[key]={'source':source,'sha256':value['adapter_sha256'],'step':value['step']}
    recoveries=[]
    for path in sorted((RUN/'training').glob('checkpoint_*'),reverse=True):
        if re.fullmatch(r'checkpoint_\d{6}_e\d{2}_c\d{6}',path.name) and (path/'trainer.pt').is_file():
            recoveries.append(path)
    return snapshots,recoveries


def trigger_signature():
    snapshots,_=checkpoint_sources()
    files=[RUN/'workflow.json',*(RUN/'evaluations').glob('*/*/results.json'),
           *(RUN/'merged').glob('*/export.json'),*(RUN/'submissions').glob('*/report.json')]
    values={'snapshots':{key:value['sha256'] for key,value in snapshots.items()},
            'reports':{str(p.relative_to(RUN)):digest(p) for p in files if p.is_file()}}
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def require_private(api,repo_id):
    api.create_repo(repo_id,repo_type='model',private=True,exist_ok=True)
    if not api.repo_info(repo_id,repo_type='model').private:
        raise RuntimeError('Refusing to upload to a public repository')


def collect(repo_id):
    BACKUP.mkdir(parents=True,exist_ok=True)
    stage=BACKUP/'upload'; stage.mkdir(exist_ok=True)
    latest=json_read(RUN/'training/latest.json')
    snapshots,recoveries=checkpoint_sources()
    records=[]
    # Pin recoveries first: they are the only original files that the trainer prunes.
    for source in recoveries:
        destination=stage/'recovery'/source.name
        try: pin_directory(source,destination)
        except FileNotFoundError:
            if source.name==latest['checkpoint']: raise
            continue
    current=stage/'recovery'/latest['checkpoint']
    if not current.is_dir(): raise RuntimeError('Latest recovery checkpoint was not pinned')
    if digest(current/'trainer.pt')!=latest['trainer_sha256'] or digest(current/'adapter/adapter_model.safetensors')!=latest['adapter_sha256']:
        raise RuntimeError('Pinned recovery checkpoint identity differs')
    for relative,value in sorted(snapshots.items()):
        destination=stage/relative; pin_directory(value['source'],destination)
        if digest(destination/'adapter_model.safetensors')!=value['sha256']:
            raise RuntimeError('Evaluation adapter hash differs')
        records.append({'path':relative,'step':value['step'],'adapter_sha256':value['sha256']})
    info=json_read(BASE/'revision.json')
    if info['revision']!=BASE_REVISION: raise RuntimeError('Base revision differs')
    for path in BASE.iterdir():
        if path.is_file() and (path.suffix in ('.json','.model','.safetensors') or path.name in ('LICENSE','README.md')):
            target=stage/'base_model'/path.name; target.parent.mkdir(exist_ok=True)
            if not target.exists(): shutil.copy2(path,target)
    if digest(stage/'base_model/model.safetensors')!=info['weights_sha256']:
        raise RuntimeError('Frozen base checkpoint hash differs')
    # Only aggregate metrics and operational metadata: no audio, transcripts or predictions.
    allowed={RUN/'training/config.json',RUN/'training/latest.json',RUN/'training/code_migration.json',
             RUN/'data/report.json',RUN/'data/plan_audit.json',RUN/'workflow.json',RUN/'comparison.json',
             RUN/'evaluation_jobs.json',*(RUN/'training').glob('epoch_*.json'),
             *(RUN/'evaluations').glob('*/*/results.json'),*(RUN/'evaluations').glob('*/snapshot.json')}
    for path in allowed:
        if path.is_file(): write_json(stage/'metadata'/path.relative_to(RUN),latest if path==RUN/'training/latest.json' else json_read(path))
    for path in Path('/app/backup_assets').rglob('*'):
        if path.is_file():
            target=stage/'packaging'/path.relative_to('/app/backup_assets'); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,target)
    for folder in (RUN/'merged').glob('epoch_*'):
        if not (folder/'export.json').is_file(): continue
        expected=json_read(folder/'export.json')['weights_sha256']
        if digest(folder/'model.safetensors')!=expected: raise RuntimeError('Merged export identity differs')
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ('.json','.model','.safetensors'):
                target=stage/'merged'/folder.name/path.name; target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists(): link_or_copy(path,target)
        if digest(stage/'merged'/folder.name/'model.safetensors')!=expected:
            raise RuntimeError('Staged merged export identity differs')
    for report_path in (RUN/'submissions').glob('*/report.json'):
        report=json_read(report_path)
        if report['state']!='verified': continue
        source=Path(report['archive'])
        if not source.is_relative_to(RUN/'submissions') or digest(source)!=report['archive_sha256']:
            raise RuntimeError('Submission archive identity differs')
        target=stage/'submissions'/source.parent.name/source.name; target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): link_or_copy(source,target)
        if digest(target)!=report['archive_sha256']:
            raise RuntimeError('Staged submission archive identity differs')
        write_json(target.parent/'report.json',report)
    metrics=[]
    for path in (stage/'metadata/evaluations').glob('epoch_*_full/full/results.json'):
        value=json_read(path)
        if value['records']==47929:
            snapshot=json_read(path.parent.parent/'snapshot.json')
            relative=str(Path(snapshot['snapshot']).relative_to(RUN))
            if relative in snapshots:
                metrics.append({'epoch':snapshot['epoch'],'step':snapshot['step'],'wer':value['wer'],'cer':value['cer'],'path':relative})
    selected=min(metrics,key=lambda value:(value['wer'],value['cer'])) if metrics else None
    if selected:
        source=stage/selected['path']
        shutil.copy2(source/'adapter_model.safetensors',stage/'adapter_model.safetensors')
        config=json_read(source/'adapter_config.json'); config['base_model_name_or_path']=BASE_ID; config['revision']=BASE_REVISION
        write_json(stage/'adapter_config.json',config)
    catalog={'repo_id':repo_id,'private':True,'run':'cohere_lora_20261014_v1','base_model':BASE_ID,
             'base_revision':BASE_REVISION,'base_sha256':info['weights_sha256'],'snapshots':records,
             'recovery_directories':[p.name for p in sorted((stage/'recovery').iterdir()) if p.is_dir() and not p.name.endswith('.next')],
             'latest_recovery':latest,'full_dev_epochs':sorted(metrics,key=lambda value:value['epoch']),
             'root_adapter_selection':selected,'captured_utc':datetime.now(timezone.utc).isoformat()}
    write_json(stage/'checkpoint_catalog.json',catalog)
    card='---\nlibrary_name: peft\npipeline_tag: automatic-speech-recognition\nbase_model: '+BASE_ID+'\nlanguage:\n- en\ntags:\n- lora\n- cohere-asr\n---\n\n'
    card+='# Cohere Transcribe SAPC2 LoRA checkpoint backup\n\nPrivate backup of the five-epoch L40S run. '
    card+=('All five training epochs are complete.\n\n' if latest.get('state')=='complete'
           else 'Training continues on Modal.\n\n')
    card+='All saved evaluation adapters are in `snapshots/`; captured complete recovery generations, including optimizer and RNG states, are in `recovery/`. The pinned original model is in `base_model/`. Source snapshot files are preserved byte for byte. The root adapter is the best available epoch by full official Dev WER, then CER; its base-model reference is normalized for HF loading.\n\n'
    card+='No training/dev audio, transcript manifests or per-record predictions are included. Aggregate scores use official normalization and SCTK on 47,929 Dev recordings.\n\n'
    card+='| Epoch | Step | Full Dev WER | Full Dev CER |\n|---|---:|---:|---:|\n'
    for metric in sorted(metrics,key=lambda value:value['epoch']):
        card+=f"| {metric['epoch']} | {metric['step']} | {100*metric['wer']:.4f}% | {100*metric['cer']:.4f}% |\n"
    card+='\n`checkpoint_catalog.json` records selection and provenance; `backup_manifest.json` records every file SHA-256. Packaging templates are under `packaging/`; merged models and verified submission ZIPs are added when the training finalizer produces them. Downloading checkpoints locally requires the user\'s instruction.\n'
    (stage/'README.md').write_text(card)
    hashes={str(path.relative_to(stage)):{'sha256':digest(path),'bytes':path.stat().st_size}
            for path in stage.rglob('*') if path.is_file() and path.name!='backup_manifest.json'
            and not any(part.endswith('.next') for part in path.relative_to(stage).parts)}
    write_json(stage/'backup_manifest.json',{'files':hashes,'catalog':catalog})
    hashes['backup_manifest.json']={'sha256':digest(stage/'backup_manifest.json'),'bytes':(stage/'backup_manifest.json').stat().st_size}
    return stage,catalog,hashes


def verify_remote(api,repo_id,revision,stage,hashes):
    remote={item.path:item for item in api.list_repo_tree(repo_id,repo_type='model',revision=revision,recursive=True,expand=True)
            if hasattr(item,'size')}
    for name,expected in hashes.items():
        item=remote.get(name)
        if item is None or item.size!=expected['bytes']: raise RuntimeError('Remote file size differs: '+name)
        if item.lfs:
            if item.lfs.sha256!=expected['sha256']: raise RuntimeError('Remote LFS SHA differs: '+name)
        else:
            path=stage/name
            checksum=hashlib.sha1(('blob '+str(expected['bytes'])+'\0').encode())
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''): checksum.update(block)
            if checksum.hexdigest()!=item.blob_id: raise RuntimeError('Remote Git blob differs: '+name)
    if not api.repo_info(repo_id,repo_type='model').private: raise RuntimeError('Repository privacy changed')
    return len(hashes)


def upload(commit,repo_id):
    from huggingface_hub import HfApi
    api=HfApi(token=os.environ['HF_TOKEN'])
    if repo_id.split('/')[0]!=api.whoami()['name']: raise RuntimeError('Use the authenticated personal namespace')
    require_private(api,repo_id)
    signature=trigger_signature()
    write_json(BACKUP/'status.json',{'state':'pinning_and_hashing','repo_id':repo_id,'private':True}); commit()
    stage,catalog,hashes=collect(repo_id); commit()
    write_json(BACKUP/'status.json',{'state':'uploading','repo_id':repo_id,'private':True,'files':len(hashes),
                                   'snapshots':len(catalog['snapshots']),'latest_step':catalog['latest_recovery']['step']}); commit()
    result=api.upload_folder(repo_id=repo_id,repo_type='model',folder_path=stage,
                             ignore_patterns=['*.next','*.next/**'],
                             commit_message=f"Back up all saved Cohere checkpoints through step {catalog['latest_recovery']['step']}")
    verified=verify_remote(api,repo_id,result.oid,stage,hashes)
    report={'state':'verified','repo_id':repo_id,'url':f'https://huggingface.co/{repo_id}','private':True,
            'commit':result.oid,'verified_files':verified,'total_bytes':sum(value['bytes'] for value in hashes.values()),
            'catalog':catalog,'trigger_signature':signature,'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(BACKUP/'report.json',report); write_json(BACKUP/'status.json',report); commit(); return report
