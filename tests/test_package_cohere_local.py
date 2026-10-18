"""Offline packaging binds the archive to actual merged/full-Dev-scored weights."""
import json
from pathlib import Path
import struct
import sys
import zipfile

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/submission'))
import package_cohere_local as packaging


def fixture_model(tmp_path):
    folder=tmp_path/'model'; folder.mkdir()
    for filename in packaging.REQUIRED-{'model.safetensors'}:
        (folder/filename).write_text(json.dumps({'model_type':'cohere_asr'} if filename=='config.json' else {}))
    (folder/'processor_config.json').write_text('{}')
    header=json.dumps({'proj_out.weight':{'dtype':'BF16','shape':[1],'data_offsets':[0,2]}}).encode()
    (folder/'model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'\0\0')
    metrics=tmp_path/'metrics.json'
    metrics.write_text(json.dumps({'records':47929,'n_utts':47929,'wer':.08,'cer':.05,
                                  'config':{'merged_weights_sha256':packaging.digest(folder/'model.safetensors')}}))
    return folder,metrics


def test_offline_package_has_complete_assets_executable_setup_and_verified_members(tmp_path):
    folder,metrics=fixture_model(tmp_path)
    report=packaging.package(folder,metrics,tmp_path/'submission.zip')
    assert report['state']=='verified' and report['local_download_performed'] is False
    with zipfile.ZipFile(report['archive']) as archive:
        assert set(archive.namelist())==set(report['member_sha256'])
        assert archive.getinfo('setup.sh').external_attr>>16 & 0o111==0o111
        assert 'base_model/model.safetensors' in archive.namelist()


def test_adapter_metrics_cannot_claim_merged_accuracy(tmp_path):
    folder,metrics=fixture_model(tmp_path)
    record=json.loads(metrics.read_text()); record['config']['merged_weights_sha256']=None; metrics.write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='actual merged weights'):
        packaging.package(folder,metrics,tmp_path/'submission.zip')


def test_partial_dev_metrics_rejected(tmp_path):
    folder,metrics=fixture_model(tmp_path)
    record=json.loads(metrics.read_text()); record['records']=1000; metrics.write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='Every official Dev'):
        packaging.package(folder,metrics,tmp_path/'submission.zip')


def test_separate_preprocessor_config_export_is_also_supported(tmp_path):
    folder,metrics=fixture_model(tmp_path)
    (folder/'processor_config.json').rename(folder/'preprocessor_config.json')
    report=packaging.package(folder,metrics,tmp_path/'submission.zip')
    assert 'base_model/preprocessor_config.json' in report['member_sha256']


def test_missing_processor_config_is_rejected(tmp_path):
    folder,metrics=fixture_model(tmp_path)
    (folder/'processor_config.json').unlink()
    with pytest.raises(RuntimeError,match='Missing processor'):
        packaging.package(folder,metrics,tmp_path/'submission.zip')
