"""Train-only sequence-distillation pilot from the verified best Cohere export."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import wave

from moonshine_tiny_utils import key,distillation_target

ROOT=Path('/runs/experiments/moonshine_tiny_20261016_v1')
OUT=ROOT/'distillation/teacher_pilot'
TEACHER=Path('/runs/experiments/cohere_lora_20261014_v1/merged/epoch_03')
WEIGHTS_SHA256='142e6a67d2e491f8a5c76c5cd50eb013731f38907293f6d13f058005d13d6413'


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); pending=path.with_name(path.name+'.next')
    pending.write_text(json.dumps(value,indent=2)+'\n'); pending.replace(path)


def run(commit,count=4096):
    import numpy as np
    import torch
    from transformers import AutoProcessor,CohereAsrForConditionalGeneration
    from normalize_hyp import normalize_text
    import quick_dev_eval as quick
    if count%4: raise ValueError('Use four equally sampled duration ranges')
    if 'L40S' not in torch.cuda.get_device_name(): raise RuntimeError('Teacher must run on Modal L40S')
    if digest(TEACHER/'model.safetensors')!=WEIGHTS_SHA256: raise RuntimeError('Teacher export changed')
    source=Path('/source/SAPC2-train-dev/manifest/Train.csv')
    dev=Path('/source/SAPC2-train-dev/manifest/Dev.csv')
    dev_speakers={r['speaker'] for r in csv.DictReader(dev.open())}
    bins=[[] for _ in range(4)]
    for row in csv.DictReader(source.open()):
        if row['speaker'] in dev_speakers: raise RuntimeError('Train/Dev speaker leakage')
        seconds=float(row['duration'])
        if not 0<seconds<=20: continue
        bucket=next(i for i,limit in enumerate((3,6,10,20)) if seconds<=limit)
        bins[bucket].append(row)
    selected=[]
    for bucket in bins:
        selected.extend(sorted(bucket,key=lambda r:key('teacher-pilot:'+r['id']))[:count//4])
    if len(selected)!=count: raise RuntimeError('Insufficient Train-only pilot records')
    selected.sort(key=lambda r:(float(r['duration']),r['id']))
    config={'teacher_sha256':WEIGHTS_SHA256,'teacher_epoch':3,'train_manifest_sha256':digest(source),
            'sample_ids_sha256':hashlib.sha256(json.dumps([r['id'] for r in selected]).encode()).hexdigest(),
            'records':count,'max_duration':20,'type':'sequence-level pseudo-labels; vocabularies are not assumed aligned',
            'uses_dev_for_pseudo_labels':False,'human_targets_retained':True,'max_train_reference_wer':.25}
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'config.json').exists() and json.loads((OUT/'config.json').read_text())!=config:
        raise RuntimeError('Distillation pilot provenance changed')
    write_json(OUT/'config.json',config); commit()
    path=OUT/'predictions.jsonl'; done={}
    if path.exists():
        data=path.read_bytes()
        if data and not data.endswith(b'\n'): path.write_bytes(data[:data.rfind(b'\n')+1])
        for line in path.open():
            row=json.loads(line)
            if row['id'] in done: raise RuntimeError('Duplicate teacher prediction')
            done[row['id']]=row
    if not set(done)<={r['id'] for r in selected}: raise RuntimeError('Teacher prediction belongs to another split')
    if len(done)==len(selected) and (OUT/'report.json').exists(): return json.loads((OUT/'report.json').read_text())
    torch.set_num_threads(8)
    processor=AutoProcessor.from_pretrained(str(TEACHER),local_files_only=True)
    model=CohereAsrForConditionalGeneration.from_pretrained(str(TEACHER),local_files_only=True,
                dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    def read(row):
        audio=Path('/prepared')/row['audio_filepath']
        if audio.parts[2:4]!=('processed','Train'): raise RuntimeError('Teacher input is not Train audio')
        with wave.open(str(audio),'rb') as stream:
            if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(16000,1,2):
                raise RuntimeError('Invalid teacher WAV')
            data=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float32)/32768.
        if abs(len(data)/16000-float(row['duration']))>.03: raise RuntimeError('Teacher WAV duration differs')
        return data
    pending=[r for r in selected if r['id'] not in done]; started=time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as readers:
        for start in range(0,len(pending),32):
            batch=pending[start:start+32]; audio=list(readers.map(read,batch))
            inputs=processor(audio,sampling_rate=16000,language='en',punctuation=True,return_tensors='pt')
            chunks=inputs.pop('audio_chunk_index')
            if len(chunks)!=len(batch) or [sample for sample,_ in chunks]!=list(range(len(batch))):
                raise RuntimeError('Pilot must have one native chunk per Train recording')
            inputs={k:v.to('cuda',dtype=torch.bfloat16) if v.is_floating_point() else v.to('cuda') for k,v in inputs.items()}
            prompt=inputs['decoder_input_ids'].shape[1]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                output=model.generate(**inputs,max_new_tokens=512,num_beams=1,do_sample=False,use_cache=True)
            texts=processor.tokenizer.batch_decode(output,skip_special_tokens=True)
            records=[]
            for index,(row,text) in enumerate(zip(batch,texts)):
                capped=not bool((output[index,prompt:]==model.config.eos_token_id).any())
                target=distillation_target(text,float(row['duration']),capped)
                hyp=normalize_text(text); refs=[row['norm_text_with_disfluency'],row['norm_text_without_disfluency']]
                we,wn=quick.score_pair(hyp,refs); ce,cn=quick.score_pair(hyp,refs,chars=True)
                wer=we/wn if wn else 1.; cer=ce/cn if cn else 1.
                accepted=target is not None and wer<=.25
                record={**row,'teacher_text':text,'accepted':accepted,'pseudo_text':target if accepted else None,
                        'teacher_train_reference_wer':wer,'teacher_train_reference_cer':cer,
                        'generation_capped':capped,'teacher_weights_sha256':WEIGHTS_SHA256}
                records.append(record); done[row['id']]=record
            with path.open('a') as stream:
                for record in records: stream.write(json.dumps(record)+'\n')
                stream.flush(); os.fsync(stream.fileno())
            progress={'state':'generating','records':len(done),'total_records':count,
                      'accepted':sum(r['accepted'] for r in done.values()),'elapsed_seconds':time.monotonic()-started}
            write_json(OUT/'progress.json',progress); commit()
            if len(done)%256<len(batch) or len(done)==count: print(json.dumps(progress),flush=True)
    report={**config,'state':'complete','accepted':sum(r['accepted'] for r in done.values()),
            'rejected':sum(not r['accepted'] for r in done.values()),'predictions_sha256':digest(path),
            'gpu':torch.cuda.get_device_name(),'note':'Train-only teacher target pilot; no student accuracy improvement is claimed'}
    write_json(OUT/'report.json',report); commit(); return report
