"""Four-core deadline qualification of the exact extracted Track 2 ZIP."""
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

SUBMISSION=Path('/app/tiny_submission')

def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.next'); pending.write_text(json.dumps(value,indent=2,allow_nan=False)); pending.replace(path)


def initialize(package):
    global MODEL
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''; os.environ['SAPC_TINY_THREADS']='1'
    os.environ['SAPC_TINY_PARTIAL_SECONDS']='2'; os.environ['SAPC_TINY_WINDOW_SECONDS']='20'
    spec=importlib.util.spec_from_file_location('submission_model',Path(package)/'model.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    MODEL=module.Model()


def accuracy_one(row):
    from local_moonshine_track2_latency import read_audio
    audio=read_audio(row['audio_filepath']); MODEL.reset()
    MODEL.set_partial_callback(lambda text:None)
    started=time.monotonic()
    for start in range(0,len(audio),1600): MODEL.accept_chunk(audio[start:start+1600])
    text=MODEL.input_finished()
    if text!=MODEL.input_finished(): raise RuntimeError('Non-idempotent EOF')
    return {'id':row['id'],'index':0,'text':text,'seconds':time.monotonic()-started}


def measured_run(package,output,budget):
    """One uninterrupted trial; old predictions are never reused for timing."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic(); deadline=started+budget
    source=Path('/source/SAPC2-train-dev/manifest')
    with (source/'Dev.csv').open(newline='') as stream: rows=list(csv.DictReader(stream))
    if len(rows)!=47929 or len({r['id'] for r in rows})!=47929: raise RuntimeError('Invalid full Dev')
    for row in rows: row['audio_filepath']=str(Path('/prepared')/row['audio_filepath'])
    # Start long recordings early to avoid a long tail on the fourth worker.
    scheduled=sorted(rows,key=lambda r:float(r['duration']),reverse=True)
    pool=mp.get_context('spawn').Pool(4,initializer=initialize,initargs=(str(package),))
    done={}
    try:
        iterator=pool.imap_unordered(accuracy_one,scheduled,chunksize=1)
        with (output/'segments.jsonl').open('w') as stream:
            for _ in rows:
                remaining=deadline-time.monotonic()
                if remaining<=0: raise TimeoutError('15,000-second deadline reached during accuracy pass')
                record=iterator.next(timeout=remaining)
                if record['id'] in done: raise RuntimeError('Duplicate CPU result')
                done[record['id']]=record; stream.write(json.dumps(record)+'\n')
                if len(done)%256==0:
                    stream.flush()
                    write_json(output/'progress.json',{'phase':'full_dev_accuracy','records':len(done),
                               'total':len(rows),'elapsed_seconds':time.monotonic()-started})
        if set(done)!={r['id'] for r in rows}: raise RuntimeError('Incomplete CPU accuracy coverage')
        accuracy_seconds=time.monotonic()-started
        pool.close(); pool.join()
    finally:
        pool.terminate(); pool.join()
    # Load the same wrapper and policy for the official paced streaming pass.
    initialize(package)
    from local_moonshine_track2_latency import probe_one,score
    with (source/'Dev_streaming.csv').open(newline='') as stream: streaming=list(csv.DictReader(stream))
    if len(streaming)!=123 or len({r['id'] for r in streaming})!=123: raise RuntimeError('Invalid streaming set')
    by_id={r['id']:r for r in rows}; results=[]; stream_started=time.monotonic()
    for row in streaming:
        if time.monotonic()>=deadline: raise TimeoutError('Deadline reached during streaming pass')
        results.append(probe_one(MODEL,row,by_id[row['id']]['audio_filepath']))
        write_json(output/'streaming_records.json',results)
        write_json(output/'progress.json',{'phase':'paced_streaming','records':len(results),
                   'total':123,'elapsed_seconds':time.monotonic()-started})
    elapsed=time.monotonic()-started
    report={'state':'complete','workers':4,'intra_op_threads_per_worker':1,'gpu_used':False,
            'accuracy_records':len(done),'accuracy_seconds':accuracy_seconds,
            'streaming_records':len(results),'streaming_seconds':time.monotonic()-stream_started,
            'streaming_metrics':score(results,streaming),'measured_inference_seconds':elapsed,
            'remaining_inference_budget_seconds':budget,'within_inference_budget':elapsed<=budget,
            'empty_accuracy_outputs':sum(not r['text'].strip() for r in done.values()),
            'same_policy_both_passes':True,'partial_interval_seconds':2,'window_seconds':20}
    write_json(output/'timing.json',report); return report


def smoke_run(package,output):
    """Exercise actual packaged inference, reset, EOF and chunk invariance."""
    from local_moonshine_track2_latency import read_audio
    with Path('/source/SAPC2-train-dev/manifest/Dev.csv').open(newline='') as stream:
        ordered=sorted(csv.DictReader(stream),key=lambda r:float(r['duration']))
    initialize(package); results=[]
    for row in (ordered[0],ordered[len(ordered)//2],ordered[-1]):
        row['audio_filepath']=str(Path('/prepared')/row['audio_filepath'])
        first=accuracy_one(row); audio=read_audio(row['audio_filepath']); events=[]
        MODEL.reset(); MODEL.set_partial_callback(events.append)
        for start in range(0,len(audio),777): MODEL.accept_chunk(audio[start:start+777])
        text=MODEL.input_finished()
        if text!=first['text']: raise RuntimeError('Chunk boundaries or callback changed final text')
        if MODEL.input_finished()!=text: raise RuntimeError('EOF changed on second call')
        results.append({'id':row['id'],'duration':float(row['duration']),
                        'nonempty':bool(text.strip()),'partial_count':len(events),
                        'chunk_boundary_and_callback_invariance':True,'eof_idempotent':True})
    MODEL.reset()
    if MODEL.input_finished()!='': raise RuntimeError('Reset leaked the previous recording')
    report={'state':'passed','records':results,'extracted_zip_inference_verified':True,
            'gpu_used':False,'threads':1,'reset_empty_stream_passed':True}
    write_json(Path(output)/'smoke.json',report); return report


def build_package(export,output,provenance):
    """Package complete files and verify every extracted byte against its source."""
    import shutil
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    staging=output/'submission'
    if staging.exists(): shutil.rmtree(staging)
    staging.mkdir()
    for name in ('model.py','setup.sh'): shutil.copy2(SUBMISSION/name,staging/name)
    (staging/'setup.sh').chmod(0o755)
    shutil.copytree(export,staging/'checkpoint',dirs_exist_ok=True)
    required={'encoder_model.onnx','decoder_model.onnx','decoder_with_past_model.onnx','config.json','tokenizer.json','preprocessor_config.json'}
    if not required<={p.name for p in (staging/'checkpoint').iterdir()}: raise RuntimeError('Incomplete ONNX package')
    write_json(staging/'provenance.json',provenance)
    manifest={str(p.relative_to(staging)):digest(p) for p in staging.rglob('*') if p.is_file()}
    write_json(staging/'SHA256SUMS.json',manifest)
    archive=output/'moonshine_tiny_submission.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3,strict_timestamps=False) as package:
        for path in sorted(staging.rglob('*')):
            if path.is_file(): package.write(path,str(path.relative_to(staging)))
    extracted=output/'extracted'
    if extracted.exists(): shutil.rmtree(extracted)
    extracted.mkdir()
    with zipfile.ZipFile(archive) as package:
        if package.testzip() is not None: raise RuntimeError('ZIP CRC failure')
        if len(package.namelist())!=len(set(package.namelist())): raise RuntimeError('Duplicate ZIP names')
        for name in package.namelist():
            if Path(name).is_absolute() or '..' in Path(name).parts: raise RuntimeError('Unsafe ZIP member')
        mode=package.getinfo('setup.sh').external_attr>>16
        if not mode&0o111: raise RuntimeError('setup.sh is not executable in ZIP')
        package.extractall(extracted)
    for name,sha in manifest.items():
        if digest(extracted/name)!=sha: raise RuntimeError('ZIP member changed: '+name)
    report={'zip':str(archive),'zip_sha256':digest(archive),'files':manifest,
            'zip_crc_and_all_member_hashes_verified':True,'extracted':str(extracted)}
    write_json(output/'package_report.json',report); return report


if __name__=='__main__':
    if sys.argv[1]=='--smoke': smoke_run(sys.argv[2],sys.argv[3])
    else: measured_run(sys.argv[1],sys.argv[2],float(sys.argv[3]))
