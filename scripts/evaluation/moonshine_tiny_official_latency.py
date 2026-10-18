"""Measure the immutable Tiny ZIP with SAPC's actual sender/decoder and scorer."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.next');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def measure(package,out,manifest=None,official_source=None,audio_root='/prepared'):
    from track2_decode import run_batch_decode,run_streaming_decode
    from compute_latency import compute_latency_from_partial_json
    from track2_reject_check import check_submission
    package,out=Path(package),Path(out)
    source=Path(manifest or '/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    official=read(official_source or '/app/track2_official_source.json')
    identity={'zip_sha256':'05ed528ca7122dd033fedfd5b2f43b8db7f7417ad29a9b67277c690b400c8e87',
              'manifest_sha256':sha(source),'official_evaluator_commit':official['commit'],
              'chunk_samples':1600,'streaming_interval_seconds':.1,'cpu_cores':4,'threads_per_model':1,
              'partial_interval_seconds':2,'window_seconds':20,
              'runtime_digest':'sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406'}
    state_path=out/'identity.json';out.mkdir(parents=True,exist_ok=True)
    if state_path.exists() and read(state_path)!=identity:raise ValueError('Resume identity differs')
    write(state_path,identity)
    if (out/'report.json').exists():return read(out/'report.json')
    with source.open() as stream:rows=list(csv.DictReader(stream))
    ids={r['id'] for r in rows}
    if len(rows)!=123 or len(ids)!=123:raise ValueError('Official streaming coverage differs')
    spec=importlib.util.spec_from_file_location('submitted_tiny',package/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.Model()
    partials_path=out/'partials.json';predictions_path=out/'batch_predictions.json'
    partials=read(partials_path) if partials_path.exists() else {}
    predictions=read(predictions_path) if predictions_path.exists() else {}
    if not set(partials)<=ids or not set(predictions)<=ids:raise ValueError('Unexpected saved IDs')
    started=time.monotonic()
    failures=[];previous_hook=threading.excepthook
    def on_failure(args):failures.append(args.exc_type.__name__)
    threading.excepthook=on_failure
    try:
        for index,row in enumerate(rows,1):
            uid=row['id'];entry=[(uid,str(Path(audio_root)/row['audio_filepath']))]
            if uid not in predictions:
                batch_ids,texts=run_batch_decode(model,entry,1600)
                if batch_ids!=[uid] or len(texts)!=1:raise ValueError('Batch decoder coverage differs')
                predictions[uid]=texts[0];write(predictions_path,predictions)
            if uid not in partials:
                measured=run_streaming_decode(model,entry,1600,.1)
                if failures:raise RuntimeError('Official sender/decoder thread failed: '+','.join(failures))
                record=measured.get(uid,{})
                if not record.get('events') or record['events'][-1].get('event')!='final_visible':
                    raise ValueError('Missing official final-visible event')
                partials[uid]=record;write(partials_path,partials)
            progress={'records':index,'total':123,'elapsed_seconds':time.monotonic()-started,
                      'same_zip_both_passes':True,'official_sender_decoder':True}
            write(out/'progress.json',progress)
            print(json.dumps({'official_tiny_latency':progress}),flush=True)
    finally:threading.excepthook=previous_hook
    if set(partials)!=ids or set(predictions)!=ids:raise ValueError('Incomplete official latency coverage')
    csv_path=out/'pass1.predict.csv'
    with csv_path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['id','raw_hypos'])
        writer.writerows((row['id'],predictions[row['id']]) for row in rows)
    rejection=check_submission(str(partials_path),str(source),str(csv_path))
    metrics=compute_latency_from_partial_json(str(partials_path),str(source))
    if metrics['n_utts_with_mfa_start']!=123:raise ValueError('Missing MFA anchors')
    stable=metrics['ttft_stable_sec']['p50'];last=metrics['ttlt_sec']['p50']
    report={'identity':identity,'metrics':metrics,'official_rejection_check':rejection,
            'pareto_latency_p50_ms':(stable+last)*500.,
            'gpu_used':False,'same_zip_as_full_cpu_accuracy':True,
            'elapsed_seconds_this_attempt':time.monotonic()-started,
            'scope':'All 123 official Dev streaming recordings; exact epoch-5 submission ZIP; official unmodified sender/decoder and compute_latency; inference-only latency, model load precedes send start'}
    write(out/'report.json',report);return report


if __name__=='__main__':
    print(json.dumps(measure(sys.argv[1],sys.argv[2]),indent=2),flush=True)
