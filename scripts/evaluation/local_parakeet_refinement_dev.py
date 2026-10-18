#!/usr/bin/env python3
"""Full official Dev evaluation of downloaded FP32 Parakeet refinement weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import json
import os
from pathlib import Path
import time

import local_cohere_dev as shared
from parakeet_full_dev_worker import batches


def validate(out,checkpoint):
    manifest=shared.ROOT/'local_parakeet_dev/Dev_full.csv'
    prepared=json.loads((manifest.parent/'manifest_summary.json').read_text())
    if shared.sha(manifest)!=prepared['manifest_sha256'] or shared.sha(Path(prepared['source_manifest']))!=prepared['source_manifest_sha256']:
        raise RuntimeError('Official Dev provenance changed')
    if prepared['source_manifest_sha256']!='c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96':
        raise RuntimeError('Unexpected official Dev manifest')
    for name,expected in prepared['reference_sha256'].items():
        if shared.sha(manifest.parent/name)!=expected: raise RuntimeError('Dev references changed')
    rows=shared.prepare(out,full_dev=True)
    for row in rows:
        stat=Path(row['audio_filepath']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(int(row['audio_size']),int(row['audio_mtime_ns'])):
            raise RuntimeError('Prepared Dev audio changed: '+row['id'])
    report=json.loads((checkpoint.parent/'provenance.json').read_text())
    for name,expected in report['member_sha256'].items():
        if shared.sha(checkpoint.parent/name)!=expected: raise RuntimeError('Checkpoint file changed: '+name)
    return rows,report


def transcribe(model,processor,rows,readers,suppress):
    import torch
    started=time.monotonic(); cpu=None; inputs=None; split=False
    audio=list(readers.map(shared.read_audio,[r['audio_filepath'] for r in rows]))
    try:
        cpu=processor(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        inputs=cpu.to('cuda').to(dtype=torch.bfloat16)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            output=model.generate(**inputs,suppress_tokens=suppress,return_dict_in_generate=True)
        # Native TDT has encoder-derived stopping: no artificial text/token cap.
        texts=processor.batch_decode(output.sequences.cpu(),skip_special_tokens=True)
        torch.cuda.synchronize(); del output,inputs,cpu
    except torch.cuda.OutOfMemoryError:
        del inputs,cpu; gc.collect(); torch.cuda.empty_cache()
        if len(rows)==1: raise
        split=True
    if split:
        middle=len(rows)//2
        result=transcribe(model,processor,rows[:middle],readers,suppress)+transcribe(model,processor,rows[middle:],readers,suppress)
        for record in result: record['oom_splits']=record.get('oom_splits',0)+1
        return result
    if len(texts)!=len(rows): raise RuntimeError('Decoder omitted a recording')
    elapsed=time.monotonic()-started
    return [{'id':row['id'],'raw_hypos':text.strip(),'duration':float(row['duration']),
             'duration_group':row['duration_group'],'elapsed_seconds':elapsed/len(rows),
             'batch_seconds':elapsed,'batch_records':len(rows),'oom_splits':0,
             'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9} for row,text in zip(rows,texts)]


def score(out,rows,report):
    done=shared.load_progress(out/'predictions.jsonl',{r['id'] for r in rows})
    if len(done)!=47929: raise RuntimeError(f"Require every Dev prediction: {len(done)}/47929")
    predictions={uid:r['raw_hypos'] for uid,r in done.items()}
    groups={'all_47929':rows,'short_le8':[r for r in rows if float(r['duration'])<=8],
            'long_gt8':[r for r in rows if float(r['duration'])>8]}
    metrics={name:shared.official_score(out,subset,predictions,name) for name,subset in groups.items()}
    result={'step':report['step'],'checkpoint':report['local_checkpoint'],'scores':metrics,
            'records':len(rows),'speakers':len({r['speaker'] for r in rows}),
            'weights_sha256':report['member_sha256']['base_model/model.safetensors'],
            'precision':'FP32 master weights with BF16 autocast',
            'empty_outputs':sum(not r['raw_hypos'].strip() for r in done.values()),
            'oom_split_records':sum(r['oom_splits']>0 for r in done.values()),
            'peak_gpu_gb':max(r['peak_gpu_gb'] for r in done.values()),
            'inference_seconds':sum(r['elapsed_seconds'] for r in done.values()),
            'scoring':'Official normalization + SCTK SGML/UNK + clipped min-two-reference WER/CER'}
    shared.write_json(out/'results.json',result)
    text=f"# Parakeet full refinement step {report['step']}: local entire Dev\n\n"
    text+='47,929 recordings, 124 speakers. FP32 master weights with BF16 autocast; official SCTK scoring.\n\n'
    text+='| Dev group | Recordings | WER | CER |\n|---|---:|---:|---:|\n'
    for name,metric in metrics.items():
        text+=f"| {name} | {metric['n_utts']} | {100*metric['wer']:.4f}% | {100*metric['cer']:.4f}% |\n"
    text+=f"\nEmpty outputs: {result['empty_outputs']}; retained in scoring. Peak GPU: {result['peak_gpu_gb']:.3f} GB.\n"
    (out/'REPORT.md').write_text(text)
    print(json.dumps(result,indent=2),flush=True)


def main():
    import torch
    import transformers
    from transformers import ParakeetForTDT,ParakeetFeatureExtractor,ParakeetTokenizer,ParakeetProcessor
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['benchmark','run','score'])
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--padded-seconds',type=float,default=96)
    args=parser.parse_args(); out=args.output.resolve(); checkpoint=args.checkpoint.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,report=validate(out,checkpoint)
        if args.action=='score': score(out,rows,report); return
        torch.set_num_threads(4); torch.manual_seed(42)
        identity={'checkpoint':str(checkpoint),'step':report['step'],
                  'weights_sha256':report['member_sha256']['base_model/model.safetensors'],
                  'sample_sha256':shared.sha(out/'sample.csv'),'torch':torch.__version__,
                  'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(),
                  'precision':'FP32 master weights / BF16 autocast','batch_size':args.batch_size,
                  'padded_seconds':args.padded_seconds,'seed':42,
                  'decoding':'Native greedy TDT with encoder-derived stopping; no external token cap',
                  'oom_policy':'Bisect batch, never drop/truncate recordings; fail if a singleton does not fit',
                  'worker_sha256':shared.sha(__file__),'scorer_sha256':shared.sha(shared.__file__)}
        config=out/'evaluation_config.json'
        if config.exists() and json.loads(config.read_text())!=identity: raise RuntimeError('Evaluation identity changed')
        shared.write_json(config,identity)
        done=shared.load_progress(out/'predictions.jsonl',{r['id'] for r in rows})
        model=ParakeetForTDT.from_pretrained(str(checkpoint),local_files_only=True,dtype=torch.float32).to('cuda').eval()
        model.generation_config.decoder_start_token_id=model.config.blank_token_id
        processor=ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                                   tokenizer=ParakeetTokenizer.from_pretrained(str(checkpoint),local_files_only=True))
        suppress=list(range(model.config.vocab_size,model.config.vocab_size+len(model.config.durations)))
        with ThreadPoolExecutor(max_workers=4) as readers:
            if args.action=='benchmark':
                result={}
                for name,subset in [('short',sorted(rows,key=lambda r:float(r['duration']))[100:132]),
                                    ('medium',sorted(rows,key=lambda r:abs(float(r['duration'])-12))[:8]),
                                    ('longest',sorted(rows,key=lambda r:float(r['duration']),reverse=True)[:1])]:
                    torch.cuda.reset_peak_memory_stats(); batch=transcribe(model,processor,subset,readers,suppress)
                    singles=[transcribe(model,processor,[r],readers,suppress)[0] for r in subset[:2]]
                    result[name]={'records':len(subset),'batch_seconds':sum(r['elapsed_seconds'] for r in batch),
                                  'peak_gpu_gb':max(r['peak_gpu_gb'] for r in batch),
                                  'oom_splits':max(r['oom_splits'] for r in batch),
                                  'single_comparisons':len(singles),
                                  'identical_single_transcripts':sum(a['raw_hypos']==b['raw_hypos'] for a,b in zip(batch,singles))}
                    shared.write_json(out/'batch_benchmark.json',result); print(json.dumps(result),flush=True)
                return
            started=time.monotonic(); processed=0; torch.cuda.reset_peak_memory_stats()
            with (out/'predictions.jsonl').open('a') as stream:
                for group in batches([r for r in rows if r['id'] not in done],args.batch_size,args.padded_seconds):
                    records=transcribe(model,processor,group,readers,suppress)
                    for record in records: stream.write(json.dumps(record)+'\n'); done[record['id']]=record
                    stream.flush(); os.fsync(stream.fileno()); processed+=len(records)
                    elapsed=time.monotonic()-started
                    progress={'completed':len(done),'total':len(rows),'step':report['step'],
                              'session_seconds':round(elapsed,1),'eta_minutes':round((len(rows)-len(done))*elapsed/processed/60,1),
                              'last_batch_seconds':records[0]['batch_seconds'],'peak_gpu_gb':max(r['peak_gpu_gb'] for r in records)}
                    shared.write_json(out/'progress.json',progress)
                    if processed<=32 or len(done)%256<len(group) or len(done)==len(rows): print(json.dumps(progress),flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
        score(out,rows,report)


if __name__=='__main__': main()
