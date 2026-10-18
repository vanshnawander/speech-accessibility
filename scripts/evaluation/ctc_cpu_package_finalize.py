"""Package first; resume paced CPU measurements one recording at a time."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import zipfile


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.next')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def package_archive(package,archive):
    """Modal mounts can have 1970 timestamps; clamp ZIP metadata only."""
    package,archive=Path(package),Path(archive)
    pending=archive.with_suffix(archive.suffix+'.next')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED,
                         strict_timestamps=False) as output:
        for path in sorted(package.rglob('*')):
            if path.is_file():
                output.write(path,path.relative_to(package).as_posix())
    pending.replace(archive)


def valid_paced_record(record):
    if not isinstance(record,dict) or not isinstance(record.get('events'),list):
        return False
    timing=record.get('timing',{})
    try:
        start,end,final=(float(timing[key]) for key in
                         ('audio_send_start_time','audio_end_oracle_time','final_visible_time'))
        if not all(math.isfinite(value) for value in (start,end,final)) or end<start or final<start:
            return False
        events=record['events']
        return bool(events and events[-1].get('event')=='final_visible'
                    and math.isfinite(float(events[-1]['time']))
                    and abs(float(events[-1]['time'])-final)<.001)
    except (KeyError,TypeError,ValueError):
        return False


def measure_one(package,uid,audio,output):
    # A fresh process avoids carrying training/benchmark native thread pools
    # into the official sender/decoder threads. Model initialization precedes
    # the official audio-send timestamp and is excluded from speech latency.
    sys.path.insert(0,str(package))
    from track2_decode import run_streaming_decode
    spec=importlib.util.spec_from_file_location('paced_submission',Path(package)/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    runtime=module.Model(package)
    failures=[]
    previous_hook=threading.excepthook
    def record_thread_failure(args):
        failures.append(args.exc_type.__name__)
    threading.excepthook=record_thread_failure
    try:
        measured=run_streaming_decode(runtime,[(uid,audio)],1600,.1)
    finally:
        threading.excepthook=previous_hook
    if failures:
        raise RuntimeError('Official streaming sender/decoder thread failed: '+','.join(failures))
    atomic_json(output,measured)


def finalize(out,commit=lambda:None,manifest=None):
    from compute_latency import compute_latency_from_partial_json
    out=Path(out);report=json.loads((out/'report.json').read_text())
    if not report.get('accuracy') or not report.get('weights_sha256'):
        raise ValueError('Verified CPU accuracy is required before packaging')
    package=out/'submission'
    current={str(path.relative_to(package)):digest(path)
             for path in sorted(package.rglob('*')) if path.is_file()}
    if not current or 'model.py' not in current:
        raise ValueError('CPU submission package is missing')
    if report.get('artifact_hashes') and report['artifact_hashes']!=current:
        raise ValueError('CPU package changed after validation')
    report['artifact_hashes']=current
    archive=out/'submission_track2.zip'
    if not report.get('submission_sha256'):
        package_archive(package,archive)
        report.update({'submission_zip':str(archive),'submission_sha256':digest(archive),
                       'latency_status':'pending'})
        atomic_json(out/'report.json',report);commit()
    elif digest(archive)!=report['submission_sha256']:
        raise ValueError('Saved CPU package ZIP differs')
    if report.get('latency_dev123'):
        return report
    manifest=Path(manifest) if manifest is not None else Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    with manifest.open() as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=123:
        raise ValueError('Expected the official 123-record streaming set')
    expected_ids={row['id'] for row in rows}
    if len(expected_ids)!=123:
        raise ValueError('Streaming manifest recording IDs are not unique')
    identity={'submission_sha256':report['submission_sha256'],'manifest_sha256':digest(manifest)}
    state_path=out/'latency_state.json';partials_path=out/'partials.json'
    if state_path.exists():
        if json.loads(state_path.read_text())!=identity:
            raise ValueError('Paced checkpoint belongs to a different package or manifest')
        partials=json.loads(partials_path.read_text()) if partials_path.exists() else {}
    else:
        partials={};atomic_json(state_path,identity);commit()
    if not isinstance(partials,dict) or not set(partials)<=expected_ids:
        raise ValueError('Paced checkpoint contains different recording IDs')
    if not all(valid_paced_record(record) for record in partials.values()):
        raise ValueError('Saved paced checkpoint has invalid timestamps')
    with tempfile.TemporaryDirectory(prefix='ctc_paced_') as temporary:
        for index,row in enumerate(rows,1):
            if row['id'] in partials:
                continue
            output=Path(temporary)/'record.json'
            subprocess.run([sys.executable,str(Path(__file__).resolve()),
                '--package',str(package),'--uid',row['id'],
                '--audio',str(Path('/prepared')/row['audio_filepath']),
                '--output',str(output)],check=True,
                timeout=max(45.,float(row['duration'])+30.))
            measured=json.loads(output.read_text())
            if set(measured)!={row['id']} or not valid_paced_record(measured[row['id']]):
                raise ValueError('Paced worker returned different IDs or invalid timestamps')
            partials.update(measured);atomic_json(partials_path,partials);commit()
            print(json.dumps({'paced_cpu_complete':index,'total':len(rows)}),flush=True)
    if set(partials)!=expected_ids:
        raise ValueError('Paced measurement does not cover the complete official recording set')
    report['latency_dev123']=compute_latency_from_partial_json(str(partials_path),str(manifest))
    report['latency_status']='complete'
    report['latency_execution']='Official per-record sender/decoder in fresh processes; model load precedes audio timing; resumable after each recording'
    atomic_json(out/'report.json',report);commit()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('package','uid','audio','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    measure_one(Path(args.package),args.uid,args.audio,Path(args.output))
