"""Private publication and immutable backup guarantees, without network access."""
import hashlib
import errno
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/submission'))
import cohere_hf_backup_worker as backup


def test_modal_hard_link_permission_failure_uses_complete_atomic_copy(tmp_path,monkeypatch):
    source=tmp_path/'source.zip'; source.write_bytes(b'verified model archive fixture')
    target=tmp_path/'target.zip'
    def denied(*args): raise PermissionError(errno.EPERM,'Hard links unsupported')
    monkeypatch.setattr(backup.os,'link',denied)
    backup.link_or_copy(source,target)
    assert backup.digest(target)==backup.digest(source)
    assert not target.with_name('target.zip.next').exists()


def test_public_repository_is_rejected():
    requested=[]
    api=SimpleNamespace(create_repo=lambda *args,**kwargs:requested.append(kwargs),
                        repo_info=lambda *args,**kwargs:SimpleNamespace(private=False))
    with pytest.raises(RuntimeError,match='public'):
        backup.require_private(api,'owner/model')
    assert requested[0]['private'] is True


def test_pinned_recovery_survives_trainer_pruning_without_copying_extra_files(tmp_path):
    source=tmp_path/'source'; (source/'adapter').mkdir(parents=True)
    (source/'trainer.pt').write_bytes(b'optimizer and RNG fixture')
    (source/'adapter/adapter_model.safetensors').write_bytes(b'adapter fixture')
    (source/'adapter/adapter_config.json').write_text('{}')
    (source/'credentials.txt').write_text('excluded fixture')
    target=tmp_path/'pinned'
    backup.pin_directory(source,target)
    shutil.rmtree(source)
    assert (target/'trainer.pt').read_bytes()==b'optimizer and RNG fixture'
    assert (target/'adapter/adapter_model.safetensors').read_bytes()==b'adapter fixture'
    assert not (target/'credentials.txt').exists()


def test_remote_size_and_lfs_sha_are_required(tmp_path):
    path=tmp_path/'adapter.safetensors'; path.write_bytes(b'adapter fixture')
    expected={'adapter.safetensors':{'bytes':path.stat().st_size,'sha256':backup.digest(path)}}
    item=SimpleNamespace(path='adapter.safetensors',size=path.stat().st_size,
                         lfs=SimpleNamespace(sha256=backup.digest(path)))
    api=SimpleNamespace(list_repo_tree=lambda *args,**kwargs:[item],
                        repo_info=lambda *args,**kwargs:SimpleNamespace(private=True))
    assert backup.verify_remote(api,'owner/model','commit',tmp_path,expected)==1
    item.lfs.sha256='wrong'
    with pytest.raises(RuntimeError,match='LFS SHA'):
        backup.verify_remote(api,'owner/model','commit',tmp_path,expected)


def test_remote_small_file_requires_git_blob_hash(tmp_path):
    data=b'configuration fixture'; (tmp_path/'config.json').write_bytes(data)
    item=SimpleNamespace(path='config.json',size=len(data),lfs=None,
                         blob_id=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest())
    api=SimpleNamespace(list_repo_tree=lambda *args,**kwargs:[item],
                        repo_info=lambda *args,**kwargs:SimpleNamespace(private=True))
    expected={'config.json':{'bytes':len(data),'sha256':backup.digest(tmp_path/'config.json')}}
    assert backup.verify_remote(api,'owner/model','commit',tmp_path,expected)==1
    item.blob_id='wrong'
    with pytest.raises(RuntimeError,match='Git blob'):
        backup.verify_remote(api,'owner/model','commit',tmp_path,expected)


def test_collect_excludes_audio_transcripts_and_predictions(tmp_path,monkeypatch):
    run=tmp_path/'run'; model=tmp_path/'base'; stage=tmp_path/'backup'
    monkeypatch.setattr(backup,'RUN',run); monkeypatch.setattr(backup,'BASE',model); monkeypatch.setattr(backup,'BACKUP',stage)
    adapter=run/'snapshots/step_001000/adapter'; adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(b'adapter fixture')
    (adapter/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':'/model/original'}))
    recovery=run/'training/checkpoint_001000_e00_c001000'; (recovery/'adapter').mkdir(parents=True)
    shutil.copy2(adapter/'adapter_model.safetensors',recovery/'adapter/adapter_model.safetensors')
    shutil.copy2(adapter/'adapter_config.json',recovery/'adapter/adapter_config.json')
    (recovery/'trainer.pt').write_bytes(b'optimizer fixture')
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value))
    write(run/'training/latest.json',{'step':1000,'checkpoint':recovery.name,
                                     'trainer_sha256':backup.digest(recovery/'trainer.pt'),
                                     'adapter_sha256':backup.digest(recovery/'adapter/adapter_model.safetensors')})
    write(run/'training/config.json',{'epochs':5})
    write(run/'evaluations/epoch_01_full/snapshot.json',{'step':1000,'epoch':1,'snapshot':str(adapter),
                                                       'adapter_sha256':backup.digest(adapter/'adapter_model.safetensors')})
    write(run/'evaluations/epoch_01_full/full/results.json',{'records':47929,'wer':.1,'cer':.05})
    write(run/'data/train.jsonl',{'text':'excluded transcript fixture'})
    (run/'evaluations/epoch_01_full/full/predictions.csv').write_text('excluded prediction fixture')
    (run/'data/audio.wav').write_bytes(b'excluded audio fixture')
    model.mkdir(); (model/'model.safetensors').write_bytes(b'base fixture')
    write(model/'revision.json',{'revision':backup.BASE_REVISION,'weights_sha256':backup.digest(model/'model.safetensors')})
    directory,catalog,files=backup.collect('owner/model')
    assert catalog['root_adapter_selection']['step']==1000
    assert json.loads((adapter/'adapter_config.json').read_text())['base_model_name_or_path']=='/model/original'
    assert json.loads((directory/'adapter_config.json').read_text())['base_model_name_or_path']==backup.BASE_ID
    assert not any(name.endswith(('.wav','train.jsonl','predictions.csv')) for name in files)
