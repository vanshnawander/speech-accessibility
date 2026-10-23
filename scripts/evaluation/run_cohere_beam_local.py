"""Resumable, matched local Cohere epoch-3/5 decoding comparison (official Dev1000).

Each native acoustic chunk is encoded once; all decoding conditions reuse that
unchanged encoder output. Fresh ModelOutput containers avoid beam-expansion
state leakage. Single-record/single-native-chunk batches match package predict.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifacts/cohere_decoding_local_20261020'
sys.path[:0] = [str(ROOT/'scripts/evaluation'), str(ROOT/'submissions/track1/cohere_beam'),
               str(ROOT/'submissions/track1/cohere_lora')]
from decoding_runtime import encode, generate, to_device
from cohere_decoding import reassemble_english

CONDITIONS = [{'name':'greedy','num_beams':1,'length_penalty':1.0}] + [
    {'name':f'beam{beam}_lp{penalty:g}','num_beams':beam,'length_penalty':penalty}
    for beam in (2,4) for penalty in (0.8,1.0,1.2)]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.next');pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');pending.replace(path)


def load_journal(path, ids):
    result={}
    if not path.exists():return result
    with path.open('rb+') as f:
        end=0
        while line:=f.readline():
            if not line.endswith(b'\n'):
                f.truncate(end);break
            item=json.loads(line);uid=item['id']
            if uid not in ids or uid in result:raise ValueError('Invalid/duplicate prediction ID')
            if set(item['conditions'])!={x['name'] for x in CONDITIONS}:raise ValueError('Incomplete condition record')
            result[uid]=item;end=f.tell()
    return result


class Telemetry:
    def __init__(self,path):
        self.path=path;self.done=threading.Event();self.rows=[]
    def __enter__(self):
        def worker():
            with self.path.open('a') as f:
                while not self.done.is_set():
                    try:
                        line=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
                        values=[float(v.strip()) for v in line.split(',')]
                        row=dict(zip(('gpu_util_percent','memory_mib','power_watts','temperature_c'),values));row['unix']=time.time()
                        self.rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                    except Exception as error:
                        f.write(json.dumps({'telemetry_error':str(error),'unix':time.time()})+'\n');f.flush()
                    self.done.wait(2)
        self.thread=threading.Thread(target=worker,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.done.set();self.thread.join(timeout=7)
    def summary(self):
        return {'samples':len(self.rows),'mean_gpu_util_percent':sum(x['gpu_util_percent'] for x in self.rows)/max(1,len(self.rows)),
                'max_memory_mib':max((x['memory_mib'] for x in self.rows),default=0),
                'max_temperature_c':max((x['temperature_c'] for x in self.rows),default=0)}


def infer_epoch(epoch, rows, limit=0):
    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from transformers import AutoProcessor,CohereAsrForConditionalGeneration
    directory=OUT/f'epoch_{epoch:02d}';directory.mkdir(exist_ok=True)
    folder=OUT/f'models/epoch_{epoch:02d}'
    while not (folder/'export.json').exists():time.sleep(2)
    export=json.loads((folder/'export.json').read_text())
    assert sha(folder/'model.safetensors')==export['weights_sha256']
    identity={'epoch':epoch,'weights_sha256':export['weights_sha256'],'sample_sha256':sha(OUT/'sample.csv'),
        'conditions':CONDITIONS,'dtype':'BF16 weights and computation; no quantization','torch':torch.__version__,
        'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(),'language':'en','punctuation':True,
        'max_new_tokens':512,'retry_max_new_tokens':1000,'native_chunk_batch_size':1,'record_batch_size':1,
        'encoder_reuse':'One encoder computation per native chunk shared by all conditions; fresh output container for each generation',
        'runtime_sha256':sha(ROOT/'submissions/track1/cohere_beam/decoding_runtime.py'),
        'worker_sha256':sha(__file__),'feature_extractor_sha256':sha(transformers.models.cohere_asr.feature_extraction_cohere_asr.__file__),
        'timing':'Per-record audio-read/preprocessing + encoder + condition-specific decoder; excludes cold initialization and other conditions; not streaming TTFT',
        'cpu_threads':4,'selection':'Lowest official Dev1000 WER, then CER, then measured inference time; development-based selection'}
    config=directory/'evaluation_config.json'
    if config.exists() and json.loads(config.read_text())!=identity:raise ValueError('Resume identity differs')
    write(config,identity)
    ids={r['id'] for r in rows};journal=directory/'predictions.jsonl';done=load_journal(journal,ids)
    pending=[r for r in rows if r['id'] not in done]
    if limit:pending=pending[:limit]
    if not pending:return {'epoch':epoch,'completed':len(done),'total':len(rows)}
    torch.set_num_threads(4);torch.manual_seed(20261020);np.random.seed(20261020)
    model=CohereAsrForConditionalGeneration.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    processor=AutoProcessor.from_pretrained(folder,local_files_only=True)
    def prepare(row):
        started=time.perf_counter();path=Path(row['audio_filepath']);deadline=time.time()+900
        while not path.is_file():
            if time.time()>deadline:raise FileNotFoundError(path)
            time.sleep(1)
        data,duration=sf.read(path,dtype='float32'),float(row['duration'])
        audio,sr=data
        if sr!=16000 or audio.ndim!=1 or abs(len(audio)/sr-duration)>.02:raise ValueError('Audio format/duration differs')
        inputs=processor([audio],sampling_rate=sr,language='en',punctuation=True,return_tensors='pt')
        chunks=inputs.pop('audio_chunk_index')
        return row,inputs,chunks,time.perf_counter()-started,sha(path)
    started=time.perf_counter();processed=0
    with ThreadPoolExecutor(1) as prefetch, journal.open('a') as stream, Telemetry(directory/'gpu_telemetry.jsonl') as telemetry:
        futures={i:prefetch.submit(prepare,r) for i,r in enumerate(pending[:3])}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            # Warm every decoding kernel before recorded condition timings.
            _,warm,_,_,_=futures[0].result();chunk=to_device(warm,0,1);encoded,_=encode(model,chunk)
            for condition in CONDITIONS:generate(model,chunk,encoded,condition['num_beams'],condition['length_penalty'],maximum=64)
            del chunk,encoded
            write(directory/'warmup.json',{'complete':True,'conditions':[c['name'] for c in CONDITIONS],'excluded_from_timing':True})
            for position,row in enumerate(pending):
                waiting=time.perf_counter();row,inputs,chunks,preprocess,audio_sha=futures.pop(position).result();data_wait=time.perf_counter()-waiting
                if position+3<len(pending):futures[position+3]=prefetch.submit(prepare,pending[position+3])
                decoded={c['name']:[] for c in CONDITIONS};seconds={c['name']:0. for c in CONDITIONS};peaks={c['name']:0. for c in CONDITIONS};caps={c['name']:False for c in CONDITIONS};retries={c['name']:0 for c in CONDITIONS}
                encoder_seconds=0.
                # Rotate execution order to avoid always timing one strategy first.
                ordered=CONDITIONS[position%len(CONDITIONS):]+CONDITIONS[:position%len(CONDITIONS)]
                for index in range(len(chunks)):
                    chunk=to_device(inputs,index,index+1);encoded,elapsed=encode(model,chunk);encoder_seconds+=elapsed
                    prompt=chunk['decoder_input_ids'].shape[1]
                    for condition in ordered:
                        name=condition['name'];torch.cuda.reset_peak_memory_stats()
                        sequences,elapsed=generate(model,chunk,encoded,condition['num_beams'],condition['length_penalty'])
                        sequence=sequences[0];seconds[name]+=elapsed
                        if model.config.eos_token_id not in sequence[prompt:]:
                            retries[name]+=1
                            sequences,elapsed=generate(model,chunk,encoded,condition['num_beams'],condition['length_penalty'],maximum=1000)
                            sequence=sequences[0];seconds[name]+=elapsed
                        caps[name]|=model.config.eos_token_id not in sequence[prompt:]
                        peaks[name]=max(peaks[name],torch.cuda.max_memory_allocated()/1e9)
                        decoded[name].append(processor.tokenizer.decode(sequence,skip_special_tokens=True))
                    del chunk,encoded
                results={c['name']:{'raw_hypos':reassemble_english(decoded[c['name']],chunks)[0],
                    'generation_capped':caps[c['name']],'retry_chunks':retries[c['name']],
                    'decoder_seconds':seconds[c['name']],'inference_seconds':preprocess+encoder_seconds+seconds[c['name']],
                    'peak_allocated_gb':peaks[c['name']]} for c in CONDITIONS}
                record={'id':row['id'],'duration':float(row['duration']),'audio_sha256':audio_sha,'chunks':len(chunks),
                    'preprocess_seconds':preprocess,'data_wait_seconds':data_wait,'encoder_seconds':encoder_seconds,'conditions':results}
                stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno());done[row['id']]=record;processed+=1
                if processed<=3 or processed%10==0 or len(done)==len(rows):
                    elapsed=time.perf_counter()-started
                    progress={'state':'decoding','epoch':epoch,'completed':len(done),'total':len(rows),'session_records':processed,
                        'elapsed_seconds':elapsed,'eta_minutes':(len(rows)-len(done))*elapsed/max(1,processed)/60,
                        'last_duration':float(row['duration']),'last_encoder_seconds':encoder_seconds,
                        'last_all_decoder_seconds':sum(seconds.values()),'peak_gpu_gb':max(peaks.values()),'telemetry':telemetry.summary()}
                    write(directory/'progress.json',progress);print(json.dumps(progress),flush=True)
    del model,processor;gc.collect();torch.cuda.empty_cache()
    status={'state':'complete' if len(done)==len(rows) else 'partial','epoch':epoch,'completed':len(done),'total':len(rows),'session_seconds':time.perf_counter()-started,'telemetry':telemetry.summary()}
    write(directory/'inference_complete.json',status)
    return status


def score_epoch(epoch,rows):
    import numpy as np
    # Import the retained official SCTK wrapper; it clears CUDA for subprocesses.
    from local_cohere_dev import official_score
    directory=OUT/f'epoch_{epoch:02d}'
    done=load_journal(directory/'predictions.jsonl',{r['id'] for r in rows})
    if len(done)!=len(rows):raise ValueError('Every record is required for scoring')
    identities=json.loads((OUT/'inputs/audio_checksums.json').read_text())
    assert all(done[r['id']]['audio_sha256']==identities[r['id']]['sha256'] for r in rows)
    summary=[]
    for condition in CONDITIONS:
        name=condition['name'];predictions={r['id']:done[r['id']]['conditions'][name]['raw_hypos'] for r in rows}
        metrics=official_score(directory,rows,predictions,name)
        assert metrics['n_utts']==1000
        cases=[done[r['id']]['conditions'][name] for r in rows]
        times=[c['inference_seconds'] for c in cases]
        entry={**condition,'epoch':epoch,'records':len(rows),'metrics':metrics,
            'inference_seconds':sum(times),'inference_seconds_p50':float(np.percentile(times,50)),
            'inference_seconds_p95':float(np.percentile(times,95)),
            'compute_rtf':sum(times)/sum(float(r['duration']) for r in rows),
            'decoder_seconds':sum(c['decoder_seconds'] for c in cases),
            'empty_outputs':sum(not c['raw_hypos'].strip() for c in cases),
            'generation_capped':sum(c['generation_capped'] for c in cases),
            'retry_chunks':sum(c['retry_chunks'] for c in cases),
            'peak_allocated_gb':max(c['peak_allocated_gb'] for c in cases)}
        summary.append(entry);write(directory/'comparison.json',{'epoch':epoch,'conditions':summary})
        print(json.dumps({'event':'scored','epoch':epoch,'condition':name,'wer':metrics['wer'],'cer':metrics['cer']}),flush=True)
    selected=min(summary,key=lambda r:(r['metrics']['wer'],r['metrics']['cer'],r['inference_seconds']))
    greedy=summary[0]
    write(directory/'comparison.json',{'epoch':epoch,'conditions':summary,'selected':selected,
        'wer_improvement_percentage_points':100*(greedy['metrics']['wer']-selected['metrics']['wer']),
        'scope':'Same fixed official-scored Dev1000; development selection, not full Dev or independent test',
        'timing':'Audio/preprocessing + shared encoder charged once per condition + its decoder. Cold initialization excluded. Not streaming TTFT.'})
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--epochs',nargs='+',type=int,default=[3,5]);parser.add_argument('--limit',type=int,default=0);parser.add_argument('--action',choices=['run','infer','score'],default='run');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows=list(csv.DictReader((OUT/'sample.csv').open()));assert len(rows)==1000
    with (OUT/'.inference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        futures=[]
        with ThreadPoolExecutor(1) as scorer:
            for epoch in args.epochs:
                if epoch not in (3,5):raise ValueError('Only requested epochs 3 and 5')
                if args.action!='score':infer_epoch(epoch,rows,args.limit)
                if args.action!='infer' and not args.limit:
                    # Wait for verified download bookkeeping before CPU scoring.
                    while not (OUT/'inputs/ready.json').exists():time.sleep(1)
                    futures.append(scorer.submit(score_epoch,epoch,rows))
            for future in futures:future.result()
    print(json.dumps({'state':'requested_comparisons_complete','epochs':args.epochs}),flush=True)


if __name__=='__main__':main()
