"""Full Dev qualification of an immutable CTC ZIP using four CPU workers."""
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import zipfile


def initialize(package):
    global MODEL
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(package))
    spec=importlib.util.spec_from_file_location('qualified_ctc',Path(package)/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);MODEL=module.Model()


def decode_one(row):
    from track2_decode import read_wave
    audio=read_wave(row['audio_filepath']);MODEL.reset();MODEL.set_partial_callback(None)
    before=time.monotonic()
    for start in range(0,len(audio),1600):MODEL.accept_chunk(audio[start:start+1600])
    text=MODEL.input_finished()
    if text!=MODEL.input_finished():raise ValueError('CPU package EOF is not idempotent')
    return {'id':row['id'],'text':text,'seconds':time.monotonic()-before}


def qualify(root,commit=lambda:None,seconds=6500):
    from compact_ctc_worker import sha,write_json
    root=Path(root);selected=json.loads((root/'report.json').read_text())
    archive=root/'submission_track2.zip'
    archive_sha=sha(archive)
    if archive_sha!=selected['submission_sha256']:raise ValueError('CPU ZIP checksum differs')
    out=root/'full_dev_4cpu';out.mkdir(exist_ok=True);package=out/'extracted'
    if (out/'report.json').exists():
        report=json.loads((out/'report.json').read_text())
        if report.get('submission_sha256')!=archive_sha:
            raise ValueError('Completed full Dev qualification belongs to a different CPU ZIP')
        return report
    from pretrained_ctc_cpu_optimize import score
    from track2_decode import run_streaming_decode
    from compute_latency import compute_latency_from_partial_json
    import glm_asr_nano_dev_worker as official
    package.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for name in zipped.namelist():
            if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unexpected ZIP path')
        zipped.extractall(package)
    config=json.loads((package/'runtime.json').read_text())
    if config['threads']!=1:raise ValueError('Four-worker qualification requires a previously validated one-thread package')
    rows=official.manifest_rows(0);started=time.monotonic();deadline=started+seconds
    scheduled=sorted(rows,key=lambda r:float(r['duration']),reverse=True)
    done={};pool=mp.get_context('spawn').Pool(4,initializer=initialize,initargs=(str(package),))
    try:
        iterator=pool.imap_unordered(decode_one,scheduled,chunksize=1)
        with (out/'predictions.jsonl').open('w') as stream:
            for _ in rows:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Bounded CPU qualification deadline exceeded')
                result=iterator.next(timeout=remaining)
                if result['id'] in done:raise ValueError('Duplicate CPU result')
                done[result['id']]=result;stream.write(json.dumps(result)+'\n')
                if len(done)%512==0:
                    stream.flush();write_json(out/'progress.json',{'phase':'full_dev','records':len(done),
                        'total':len(rows),'elapsed_seconds':time.monotonic()-started});commit()
            pool.close();pool.join()
    finally:pool.terminate();pool.join()
    accuracy_seconds=time.monotonic()-started
    if set(done)!={r['id'] for r in rows}:raise ValueError('Missing full Dev recordings')
    metrics=score(rows,[done[r['id']]['text'] for r in rows],out/'official_score')
    initialize(package)
    streaming=Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    with streaming.open() as stream:entries=[(r['id'],str(Path('/prepared')/r['audio_filepath'])) for r in csv.DictReader(stream)]
    if len(entries)!=123:raise ValueError('Streaming manifest differs')
    if time.monotonic()>deadline:raise TimeoutError('CPU qualification exhausted before paced streaming')
    partials=run_streaming_decode(MODEL,entries,1600,.1)
    write_json(out/'partials.json',partials)
    report={'accuracy':metrics,'records':len(rows),'workers':4,'threads_per_worker':1,'gpu_used':False,
        'submission_sha256':sha(archive),'accuracy_seconds':accuracy_seconds,
        'total_seconds':time.monotonic()-started,'cpu_hard_resource_seconds':7200,
        'latency_dev123':compute_latency_from_partial_json(str(out/'partials.json'),str(streaming)),
        'empty_predictions':sum(not p['text'].strip() for p in done.values()),
        'scope':'Full Dev includes the Dev500 selection set; not an untouched test set',
        'cpu_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')}
    write_json(out/'report.json',report);commit();return report
