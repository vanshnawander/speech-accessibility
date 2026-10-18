import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile
from types import ModuleType

import pytest

from scripts.evaluation import ctc_cpu_package_finalize as worker


def paced_record():
    return {'events':[{'event':'final_visible','time':2.,'text':'example'}],
            'timing':{'audio_send_start_time':1.,'audio_end_oracle_time':1.5,'final_visible_time':2.}}


def test_archive_keeps_exact_bytes_with_1970_source_timestamps(tmp_path):
    package=tmp_path/'submission';package.mkdir()
    model=package/'model.py';model.write_bytes(b'# exact model bytes\n\x00')
    nested=package/'assets';nested.mkdir();weights=nested/'model.onnx'
    weights.write_bytes(bytes(range(256)))
    os.utime(model,(0,0));os.utime(weights,(0,0))
    archive=tmp_path/'submission_track2.zip'
    worker.package_archive(package,archive)
    assert model.stat().st_mtime==0 and weights.stat().st_mtime==0
    assert not archive.with_suffix('.zip.next').exists()
    with zipfile.ZipFile(archive) as packaged:
        assert set(packaged.namelist())=={'model.py','assets/model.onnx'}
        assert packaged.read('model.py')==model.read_bytes()
        assert packaged.read('assets/model.onnx')==weights.read_bytes()
        assert all(item.date_time==(1980,1,1,0,0,0) for item in packaged.infolist())


def test_package_is_preserved_and_paced_resume_skips_completed_records(tmp_path,monkeypatch):
    package=tmp_path/'submission';package.mkdir();(package/'model.py').write_text('# model')
    (tmp_path/'report.json').write_text(json.dumps({'accuracy':{'wer':.2},'weights_sha256':'a'*64}))
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','audio_filepath','duration']);writer.writeheader()
        writer.writerows({'id':str(i),'audio_filepath':f'{i}.wav','duration':.1} for i in range(123))
    scorer=ModuleType('compute_latency');scorer.compute_latency_from_partial_json=lambda *_:{'measured':123}
    monkeypatch.setitem(sys.modules,'compute_latency',scorer)
    calls=[]
    def interrupted(command,**kwargs):
        uid=command[command.index('--uid')+1];calls.append(uid)
        if uid=='1':raise subprocess.TimeoutExpired(command,45)
        Path(command[command.index('--output')+1]).write_text(json.dumps({uid:paced_record()}))
    monkeypatch.setattr(worker.subprocess,'run',interrupted)
    with pytest.raises(subprocess.TimeoutExpired):worker.finalize(tmp_path,manifest=manifest)
    saved=json.loads((tmp_path/'report.json').read_text());assert saved['submission_sha256']
    assert set(json.loads((tmp_path/'partials.json').read_text()))=={'0'}
    def completed(command,**kwargs):
        uid=command[command.index('--uid')+1];calls.append(uid)
        Path(command[command.index('--output')+1]).write_text(json.dumps({uid:paced_record()}))
    monkeypatch.setattr(worker.subprocess,'run',completed)
    report=worker.finalize(tmp_path,manifest=manifest)
    assert calls.count('0')==1
    assert report['submission_sha256']==saved['submission_sha256']
    assert report['latency_status']=='complete'
    (package/'model.py').write_text('# changed')
    with pytest.raises(ValueError,match='changed after validation'):worker.finalize(tmp_path,manifest=manifest)


def test_paced_record_rejects_missing_or_nonfinite_timing():
    assert worker.valid_paced_record(paced_record())
    assert not worker.valid_paced_record({'events':[],'timing':{}})
    record=paced_record();record['timing']['audio_send_start_time']=float('nan')
    assert not worker.valid_paced_record(record)


def test_official_decoder_thread_exception_cannot_become_successful_empty_result(tmp_path,monkeypatch):
    package=tmp_path/'submission';package.mkdir()
    (package/'model.py').write_text('class Model:\n    def __init__(self,root): pass\n')
    decoder=ModuleType('track2_decode')
    def failing_decode(*args):
        def fail():
            raise ValueError('native decoder failure')
        child=threading.Thread(target=fail);child.start();child.join()
        return {'example':paced_record()}
    decoder.run_streaming_decode=failing_decode
    monkeypatch.setitem(sys.modules,'track2_decode',decoder)
    previous_hook=threading.excepthook
    output=tmp_path/'measurement.json'
    with pytest.raises(RuntimeError,match='thread failed: ValueError'):
        worker.measure_one(package,'example','example.wav',output)
    assert threading.excepthook is previous_hook
    assert not output.exists()
