"""Cohere LoRA training and reproducible official evaluation on Modal L40S."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time

import cohere_transcribe_worker as base
import glm_asr_nano_dev_worker as official
from cohere_decoding import reassemble_english
from moonshine_refinement_utils import learning_rate

ROOT = Path('/runs/experiments/cohere_lora_20261014_v1')
MODEL = base.MODEL
SEED = 20261014
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'relative_k_proj',
           'linear1', 'linear2', 'fc1', 'fc2']
sha256 = official.sha256
write_json = official.write_json


def clean_raw(raw):
    text = re.sub(r'^#dis\s*', '', raw.strip())
    if re.search(r'\{\s*[wu]\s*:|\bunk\b', text, re.I):
        return None
    text = re.sub(r'\[[^\]]*\]', ' ', text)
    for left, right in [(r'\(', r'\)'), (r'\{', r'\}')]:
        text = re.sub(left + r'([^(){}]*)' + right,
                      lambda match: re.sub(r'^\s*[A-Za-z]+:\s*', '', match[1]), text)
    text = re.sub(r'\b\w+-(?=\s|$)', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if text and not any(c in text for c in '{}[]()#') else None


def target_windows(tokens, prompt_length, maximum=1024):
    """Score every target once, using unscored context if a transcript exceeds context."""
    if len(tokens) + prompt_length - 1 <= maximum:
        return [([], tokens)]
    stride = maximum - prompt_length - 255
    if stride <= 0:
        raise ValueError('Invalid decoder context')
    return [(tokens[max(0, start-256):start], tokens[start:start+stride])
            for start in range(0, len(tokens), stride)]


def prepare(commit):
    from transformers import AutoProcessor, AutoConfig
    folder = ROOT / 'data'
    folder.mkdir(parents=True, exist_ok=True)
    train_path = Path('/source/SAPC2-train-dev/manifest/Train.csv')
    signature = {'train_sha256': sha256(train_path), 'dev_sha256': official.SOURCE_SHA256,
                 'revision': base.REVISION, 'all_official_train_speakers': True,
                 'train_speaker_holdout': False, 'target_policy': 'clean raw; normalized fallback; mask unknown tokens',
                 'schema': 1}
    marker = folder / 'report.json'
    if marker.exists():
        report = json.loads(marker.read_text())
        if report['signature'] != signature or sha256(folder/'train.jsonl') != report['cache_sha256']:
            raise RuntimeError('Training provenance differs')
        return report
    model_info = json.loads((MODEL/'revision.json').read_text())
    if model_info['revision'] != base.REVISION or sha256(MODEL/'model.safetensors') != model_info['weights_sha256']:
        raise RuntimeError('Base checkpoint identity changed')
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    prompt = processor.get_decoder_prompt_ids(language='en', punctuation=True)
    dev_speakers = {r['speaker'] for r in official.manifest_rows()}
    counts, seen, speakers, max_duration, max_tokens, hours = {}, set(), set(), 0., 0, 0.
    pending = folder/'train.jsonl.next'
    units = 0
    with train_path.open(newline='') as source, pending.open('w') as output:
        for row in csv.DictReader(source):
            if row['id'] in seen or row['speaker'] in dev_speakers:
                raise RuntimeError('Duplicate ID or Train/Dev speaker leakage')
            seen.add(row['id']); speakers.add(row['speaker'])
            seconds = float(row['duration'])
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError('Invalid Train duration')
            path = Path(row['audio_filepath'])
            if path.parts[:3] != ('processed','Train',row['speaker']) or len(path.parts) != 4:
                raise RuntimeError('Unexpected Train audio path')
            path = Path('/prepared')/path
            if not path.is_file():
                raise FileNotFoundError(path)
            raw = clean_raw(row['text'])
            target = raw if raw is not None else row['norm_text_with_disfluency'].strip()
            policy = 'clean_raw' if raw is not None else 'normalized_fallback'
            counts[policy] = counts.get(policy, 0) + 1
            target = re.sub(r'\bunk\b', processor.tokenizer.unk_token, target, flags=re.I)
            tokens = processor.tokenizer(target, add_special_tokens=False)['input_ids'] + [processor.tokenizer.eos_token_id]
            counts['masked_unknown_tokens'] = counts.get('masked_unknown_tokens',0) + tokens.count(processor.tokenizer.unk_token_id)
            windows = target_windows(tokens, len(prompt), config.max_position_embeddings)
            counts['multi_window_recordings'] = counts.get('multi_window_recordings',0) + (len(windows)>1)
            for index, (context, scored) in enumerate(windows):
                unit = {'id': f"{row['id']}::target{index}", 'record_id': row['id'], 'speaker': row['speaker'],
                        'audio_filepath': str(path), 'duration': seconds, 'text': target,
                        'decoder_context': context, 'tokens': scored,
                        'loss_tokens': sum(t != processor.tokenizer.unk_token_id for t in scored),
                        'original_token_count': len(tokens), 'target_window': index}
                if unit['loss_tokens'] < 1:
                    # An entirely unknown intermediate window has no valid loss.
                    # Keep it in the cache/coverage; the sampler pairs it with known targets.
                    unit['loss_tokens'] = 0
                output.write(json.dumps(unit)+'\n')
                units += 1
            max_duration=max(max_duration,seconds); max_tokens=max(max_tokens,len(tokens)); hours+=seconds/3600
    if len(seen) != 336075 or len(speakers) != 875:
        raise RuntimeError('Expected the entire 336,075-record / 875-speaker official Train set')
    pending.replace(folder/'train.jsonl')
    report = {'signature':signature,'official_train_records':len(seen),'training_units':units,
              'train_speakers':len(speakers),'train_dev_speaker_overlap':0,'excluded_records':0,
              'audio_hours':hours,'max_duration':max_duration,'max_target_tokens':max_tokens,
              'decoder_max_positions':config.max_position_embeddings,'counts':counts,
              'cache_sha256':sha256(folder/'train.jsonl'),'weights_sha256':model_info['weights_sha256']}
    write_json(marker,report); commit()
    return report


def read_data():
    report=json.loads((ROOT/'data/report.json').read_text())
    if sha256(MODEL/'model.safetensors')!=report['weights_sha256']:
        raise RuntimeError('Frozen base checkpoint changed')
    path=ROOT/'data/train.jsonl'
    if sha256(path)!=report['cache_sha256']:
        raise RuntimeError('Training cache changed')
    return report,[json.loads(line) for line in path.open()]


def plan_epoch(rows, epoch, policy):
    """Every unit once; duration-homogeneous microbatches mixed across updates."""
    rng=random.Random(SEED+epoch)
    if not rows or min(policy[k] for k in ('max_items','padded_seconds','attention_cost','accumulation'))<=0:
        raise ValueError('Nonempty data and positive batch limits required')
    token_budget=policy.get('padded_decoder_tokens',8192)
    buckets=[[] for _ in range(8)]
    boundaries=(3,6,12,24,48,96,192)
    for index,row in enumerate(rows):
        seconds=float(row['duration'])
        if not math.isfinite(seconds) or seconds<=0 or seconds>policy['padded_seconds'] or seconds**2>policy['attention_cost']:
            raise ValueError('Even one complete recording cannot fit the configured policy')
        bucket=next((i for i,limit in enumerate(boundaries) if seconds<=limit),7)
        buckets[bucket].append(index)
    packed=[]
    for bucket in buckets:
        rng.shuffle(bucket); batches=[]; batch=[]; longest=0.; target_width=0
        for index in bucket:
            duration=max(longest,float(rows[index]['duration'])); count=len(batch)+1
            width=len(rows[index]['tokens'])+len(rows[index]['decoder_context'])+8
            if width>token_budget: raise ValueError('Single decoder target exceeds padded-token budget')
            if batch and (count>policy['max_items'] or count*duration>policy['padded_seconds'] or count*duration**2>policy['attention_cost'] or count*max(target_width,width)>token_budget):
                batches.append(batch); batch=[]; longest=0.; target_width=0
            batch.append(index); longest=max(longest,float(rows[index]['duration']))
            target_width=max(target_width,width)
        if batch: batches.append(batch)
        rng.shuffle(batches); packed.append(deque(batches))
    updates=[]
    while any(packed):
        update=[]
        for _ in range(policy['accumulation']):
            active=[i for i,q in enumerate(packed) if q]
            if not active: break
            selected=rng.choices(active,weights=[len(packed[i]) for i in active],k=1)[0]
            update.append(packed[selected].popleft())
        updates.append(update)
    return updates


def load_model(adapter=None, training=True, checkpointing=False):
    import torch
    from transformers import AutoProcessor,CohereAsrForConditionalGeneration
    from peft import LoraConfig,PeftModel,get_peft_model
    processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
    model=CohereAsrForConditionalGeneration.from_pretrained(str(MODEL),local_files_only=True,
                                                          dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    if adapter:
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=training,autocast_adapter_dtype=True)
    else:
        model=get_peft_model(model,LoraConfig(r=32,lora_alpha=64,lora_dropout=.05,
                                             target_modules=TARGETS,bias='none'))
    if training:
        processor.feature_extractor.max_audio_clip_s=185.
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.config.use_cache=False
        model.train(); base.freeze_batchnorm(model)
    else:
        model.eval()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if training and (not named or any('lora_' not in n or p.dtype!=torch.float32 for n,p in named)):
        raise RuntimeError('Only FP32 LoRA adapters may train')
    if training and not any('.encoder.' in n for n,p in named):
        raise RuntimeError('Speech encoder has no adapters')
    return model,processor,named


def collate_cpu(processor, rows, readers):
    import torch
    audio=list(readers.map(official.read_audio,[{'id':r['record_id'],'path':r['audio_filepath'],
                                               'duration':float(r['duration'])} for r in rows]))
    inputs=processor(audio,sampling_rate=16000,language='en',punctuation=True,return_tensors='pt')
    base.validate_training_chunks(inputs.pop('audio_chunk_index'),len(rows))
    prompt=processor.get_decoder_prompt_ids(language='en',punctuation=True)
    sequences=[base.target_sequences(prompt+r['decoder_context'],r['tokens']) for r in rows]
    width=max(len(ids) for ids,_ in sequences)
    decoder=torch.full((len(rows),width),processor.tokenizer.pad_token_id,dtype=torch.long)
    labels=torch.full_like(decoder,-100); mask=torch.zeros_like(decoder)
    for i,(ids,targets) in enumerate(sequences):
        decoder[i,:len(ids)]=torch.tensor(ids); labels[i,:len(targets)]=torch.tensor(targets); mask[i,:len(ids)]=1
    labels[labels==processor.tokenizer.unk_token_id]=-100
    inputs['decoder_input_ids']=decoder; inputs['decoder_attention_mask']=mask; inputs['labels']=labels
    return {k:v.pin_memory() for k,v in inputs.items()}


def to_gpu(inputs):
    import torch
    return {k:v.to('cuda',dtype=torch.bfloat16,non_blocking=True) if v.is_floating_point()
            else v.to('cuda',non_blocking=True) for k,v in inputs.items()}


class Utilization:
    def __enter__(self):
        import pynvml
        pynvml.nvmlInit(); self.nv=pynvml; self.handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.values=[]; self.stop=threading.Event()
        def sample():
            while not self.stop.wait(.25):
                self.values.append(self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start(); return self
    def report(self):
        values=sorted(self.values)
        return {'samples':len(values),'mean_percent':sum(values)/len(values) if values else None,
                'p95_percent':values[min(len(values)-1,int(len(values)*.95))] if values else None,
                'max_percent':max(values) if values else None}
    def __exit__(self,*args):
        self.stop.set(); self.thread.join(); self.nv.nvmlShutdown()


def benchmark(commit):
    import torch
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic=True
    torch.set_num_threads(8); torch.manual_seed(SEED)
    if 'L40S' not in torch.cuda.get_device_name(): raise RuntimeError('Expected L40S')
    report,rows=read_data()
    output=ROOT/'benchmark'; output.mkdir(exist_ok=True)
    cases={}
    for name,low,high in [('short',0,3),('medium',6,12),('long',24,48),('longest',120,181)]:
        choices=[r for r in rows if low<float(r['duration'])<=high]
        cases[name]=sorted(choices,key=lambda r:float(r['duration']),reverse=True)
    policies=[{'max_items':64,'padded_seconds':256,'attention_cost':40000,'accumulation':4,'checkpointing':False},
              {'max_items':128,'padded_seconds':256,'attention_cost':40000,'accumulation':4,'checkpointing':False},
              {'max_items':64,'padded_seconds':512,'attention_cost':65000,'accumulation':4,'checkpointing':False},
              {'max_items':128,'padded_seconds':768,'attention_cost':140000,'accumulation':4,'checkpointing':True}]
    results=[]
    for policy in policies:
        model,processor,named=load_model(checkpointing=policy['checkpointing'])
        optimizer=torch.optim.AdamW([p for _,p in named],lr=1e-4,betas=(.9,.999),weight_decay=.01,fused=True)
        summary={'policy':policy,'cases':{},'trainable_parameters':sum(p.numel() for _,p in named),
                 'total_parameters':sum(p.numel() for p in model.parameters()),'target_module_count':len(named)//2}
        with ThreadPoolExecutor(max_workers=8) as readers:
            for name,choices in cases.items():
                duration=float(choices[0]['duration'])
                count=max(1,min(policy['max_items'],int(policy['padded_seconds']/duration),int(policy['attention_cost']/duration**2)))
                subset=choices[:count]
                inputs=None; loss=None
                try:
                    inputs=to_gpu(collate_cpu(processor,subset,readers))
                    torch.cuda.reset_peak_memory_stats(); tick=time.monotonic()
                    with Utilization() as utilization:
                        for repeat in range(4):
                            if repeat==2:
                                tick=time.monotonic(); utilization.values.clear(); torch.cuda.reset_peak_memory_stats()
                            optimizer.zero_grad(set_to_none=True)
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                loss=model(**inputs,use_cache=False).loss
                            loss.backward()
                            norm=torch.nn.utils.clip_grad_norm_([p for _,p in named],1.,error_if_nonfinite=True)
                            if any(p.grad is None for _,p in named): raise RuntimeError('An adapter did not receive gradient')
                            optimizer.step(); torch.cuda.synchronize()
                        elapsed=(time.monotonic()-tick)/2
                    summary['cases'][name]={'records':len(subset),'seconds':elapsed,'records_per_second':len(subset)/elapsed,
                                            'audio_seconds_per_second':sum(float(r['duration']) for r in subset)/elapsed,
                                            'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'loss':float(loss.detach()),
                                            'gradient_norm':float(norm),'utilization':utilization.report(),'state':'passed'}
                except torch.cuda.OutOfMemoryError:
                    summary['cases'][name]={'records':len(subset),'state':'oom'}
                finally:
                    del inputs,loss; optimizer.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
                print(json.dumps({'event':'batch_benchmark','policy':policy,'case':name,'result':summary['cases'][name]}),flush=True)
        results.append(summary)
        write_json(ROOT/'benchmark.json',{'gpu':torch.cuda.get_device_name(),'results':results,'data':report}); commit()
        del model,processor,optimizer,named; gc.collect(); torch.cuda.empty_cache()
    eligible=[r for r in results if all(c['state']=='passed' and c['peak_gpu_gb']<44 for c in r['cases'].values())]
    if not eligible: raise RuntimeError('No L40S policy passed complete short/long/worst-case training')
    proportions={name:sum(low<float(r['duration'])<=high for r in rows)/len(rows)
                 for name,low,high in [('short',0,3),('medium',3,20),('long',20,120),('longest',120,181)]}
    winner=min(eligible,key=lambda r:sum(proportions[name]/r['cases'][name]['records_per_second'] for name in proportions))
    selection={'gpu':torch.cuda.get_device_name(),'deterministic':True,'results':results,'data':report,'selected_policy':winner['policy'],
               'trainable_parameters':winner['trainable_parameters'],'selection':'Fastest duration-weighted seconds/record among all-case passes below 44 GB'}
    write_json(ROOT/'benchmark.json',selection); commit(); return selection


class EvaluationSlice(Exception):
    pass


def eval_batches(rows):
    batch=[]; longest=0.
    for row in sorted(rows,key=lambda r:(float(r['duration']),r['id'])):
        duration=max(longest,float(row['duration']))
        if batch and (len(batch)>=64 or (len(batch)+1)*duration>512):
            yield batch; batch=[]; longest=0.
        batch.append(row); longest=max(longest,float(row['duration']))
    if batch: yield batch


def predict_batch(model, processor, rows, readers):
    import torch
    audio=list(readers.map(official.read_audio,[{'id':r['id'],'path':r['audio_filepath'],
                                               'duration':float(r['duration'])} for r in rows]))
    inputs=processor(audio,sampling_rate=16000,language='en',punctuation=True,return_tensors='pt')
    chunks=inputs.pop('audio_chunk_index'); prompt=inputs['decoder_input_ids'].shape[1]
    texts=['']*len(chunks); capped=[False]*len(chunks)
    def generate(start,end):
        group=None
        try:
            group=to_gpu({k:v[start:end] for k,v in inputs.items()})
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                output=model.generate(**group,do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True)
            sequences=output.cpu().tolist(); del output,group; group=None
        except torch.cuda.OutOfMemoryError:
            del group; gc.collect(); torch.cuda.empty_cache()
            if end-start==1: raise
            middle=(start+end)//2; generate(start,middle); generate(middle,end); return
        for index,sequence in enumerate(sequences,start):
            if model.config.eos_token_id not in sequence[prompt:]:
                one=to_gpu({k:v[index:index+1] for k,v in inputs.items()})
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    retry=model.generate(**one,do_sample=False,num_beams=1,max_new_tokens=1000,use_cache=True)
                sequence=retry[0].cpu().tolist(); del one,retry
            capped[index]=model.config.eos_token_id not in sequence[prompt:]
            texts[index]=processor.tokenizer.decode(sequence,skip_special_tokens=True)
    for start in range(0,len(chunks),32): generate(start,min(start+32,len(chunks)))
    merged=reassemble_english(texts,chunks)
    if len(merged)!=len(rows): raise RuntimeError('Evaluation omitted an original recording')
    flags=[any(capped[i] for i,(sample,_) in enumerate(chunks) if sample==index) for index in range(len(rows))]
    return merged,flags


def decode_model(commit, model, processor, tag, limit, snapshot, deadline=None, merged=False):
    import torch
    folder=ROOT/'evaluations'/tag/('full' if not limit else f'sample_{limit}')
    folder.mkdir(parents=True,exist_ok=True)
    rows=official.manifest_rows(limit)
    config={'model':base.MODEL_ID,'revision':base.REVISION,'manifest_sha256':official.SOURCE_SHA256,
            'base_weights_sha256':json.loads((MODEL/'revision.json').read_text())['weights_sha256'],
            'adapter_sha256':None if merged else sha256(snapshot/'adapter_model.safetensors'),
            'merged_weights_sha256':sha256(snapshot/'model.safetensors') if merged else None,'snapshot':str(snapshot),
            'records':len(rows),'dtype':'BF16 merged weights / BF16 autocast' if merged else 'BF16 frozen base / FP32 LoRA / BF16 autocast',
            'language':'en','punctuation':True,'max_new_tokens':512,'retry_max_new_tokens':1000,
            'generation_cap_behavior':'retain bounded output, flag original recording',
            'record_batch_limit':64,'padded_seconds':512,'native_chunk_batch_limit':32}
    path=folder/'config.json'
    if path.exists() and json.loads(path.read_text())!=config: raise RuntimeError('Evaluation identity changed')
    write_json(path,config)
    log=folder/'segments.jsonl'
    if log.exists():
        data=log.read_bytes()
        if data and not data.endswith(b'\n'):
            end=data.rfind(b'\n')+1
            (folder/f'interrupted_tail_{time.time_ns()}.bin').write_bytes(data[end:]); log.write_bytes(data[:end])
    done=official.load_progress(log,{(r['id'],0) for r in rows})
    started=time.monotonic(); initial=len(done); last_commit=initial
    model.eval()
    try:
        with ThreadPoolExecutor(max_workers=8) as readers,log.open('a') as stream:
            for batch in eval_batches([r for r in rows if (r['id'],0) not in done]):
                texts,caps=predict_batch(model,processor,batch,readers)
                for row,text,cap in zip(batch,texts,caps):
                    record={'id':row['id'],'index':0,'text':text,'generation_capped':cap}
                    stream.write(json.dumps(record)+'\n'); done[(row['id'],0)]=record
                if len(done)-last_commit>=256 or len(done)==len(rows) or (deadline and time.monotonic()>deadline):
                    stream.flush(); os.fsync(stream.fileno())
                    elapsed=time.monotonic()-started
                    progress={'state':'decoded' if len(done)==len(rows) else 'decoding','completed_records':len(done),
                              'total_records':len(rows),'tag':tag,'limit':limit,'records_per_second':(len(done)-initial)/max(elapsed,.001),
                              'generation_cap_records':sum(r.get('generation_capped',False) for r in done.values()),
                              'updated_utc':datetime.now(timezone.utc).isoformat()}
                    write_json(folder/'decode_progress.json',progress); commit(); last_commit=len(done)
                    print(json.dumps({'event':'dev_decode',**progress}),flush=True)
                if deadline and time.monotonic()>deadline and len(done)<len(rows): raise EvaluationSlice(tag)
    finally:
        model.train(); base.freeze_batchnorm(model)
    return {'state':'decoded','records':len(done),'total_records':len(rows)}


def official_score(commit, tag, limit):
    official.MODEL_ID=base.MODEL_ID; official.OUT_ROOT=ROOT/'evaluations'/tag
    result=official.score(commit,limit)
    folder=official.OUT_ROOT/('full' if not limit else f'sample_{limit}')
    rows=official.manifest_rows(limit)
    done=official.load_progress(folder/'segments.jsonl',{(r['id'],0) for r in rows})
    result['generation_cap_records']=sum(r.get('generation_capped',False) for r in done.values())
    result['empty_outputs']=sum(not r['text'].strip() for r in done.values())
    write_json(folder/'results.json',result); commit(); return result


def make_optimizer(named):
    import torch
    return torch.optim.AdamW([p for _,p in named],lr=1e-4,betas=(.9,.999),weight_decay=.01,fused=True)


def update(model, optimizer, named, groups, rows, prepared, lr):
    import torch
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups: group['lr']=lr
    tokens=sum(rows[i]['loss_tokens'] for indices in groups for i in indices)
    if tokens<=0: raise RuntimeError('No known target token in optimizer update')
    total=torch.zeros((),device='cuda'); waiting=0.; timings=[]
    for indices,future in zip(groups,prepared):
        tick=time.monotonic(); cpu_inputs=future.result(); waiting+=time.monotonic()-tick
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(); inputs=to_gpu(cpu_inputs)
        weight=sum(rows[i]['loss_tokens'] for i in indices)/tokens
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(**inputs,use_cache=False).loss
        total+=loss.detach()*weight; (loss*weight).backward(); end.record()
        timings.append((start,end))
        del inputs,loss,cpu_inputs
    norm=torch.nn.utils.clip_grad_norm_([p for _,p in named],1.,error_if_nonfinite=True)
    if any(p.grad is None for _,p in named): raise RuntimeError('A LoRA tensor has no gradient')
    optimizer.step(); torch.cuda.synchronize()
    value=float(total)
    if not math.isfinite(value): raise RuntimeError('Nonfinite token NLL')
    return {'loss':value,'tokens':tokens,'gradient_norm':float(norm),'data_wait_seconds':waiting,
            'forward_backward_gpu_seconds':sum(start.elapsed_time(end) for start,end in timings)/1000}


def recovery_smoke(commit):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    _,rows=read_data(); policy=json.loads((ROOT/'benchmark.json').read_text())['selected_policy']
    location=ROOT/'smoke'; location.mkdir(exist_ok=True)
    short=sorted([r for r in rows if float(r['duration'])<8],key=lambda r:hashlib.sha256(r['id'].encode()).digest())[:16]
    groups=[list(range(8)),list(range(8,16))]
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.set_num_threads(8)
    model,processor,named=load_model(checkpointing=policy['checkpointing']); optimizer=make_optimizer(named)
    losses=[]; norms=[]; original_names=[n for n,_ in named]; rng_after2=None
    with ThreadPoolExecutor(max_workers=8) as readers:
        for step in range(1,5):
            with ThreadPoolExecutor(max_workers=1) as features:
                futures=[features.submit(collate_cpu,processor,[short[i] for i in group],readers) for group in groups]
                event=update(model,optimizer,named,groups,short,futures,1e-4); losses.append(event['loss']); norms.append(event['gradient_norm'])
            if step==2:
                model.save_pretrained(str(location/'adapter'))
                torch.save({'optimizer':optimizer.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                            'parameter_names':original_names},location/'trainer.pt')
                rng_after2=sha256(location/'trainer.pt')
                commit()
        model.save_pretrained(str(location/'expected_step4'))
    del model,processor,optimizer,named; gc.collect(); torch.cuda.empty_cache()
    model,processor,named=load_model(location/'adapter',checkpointing=policy['checkpointing']); optimizer=make_optimizer(named)
    state=torch.load(location/'trainer.pt',map_location='cpu',weights_only=False)
    restored_names=[n for n,_ in named]
    name_differences=[(a,b) for a,b in zip(original_names,restored_names) if a!=b]
    optimizer.load_state_dict(state['optimizer'])
    from peft import get_peft_model_state_dict
    restored_adapter=get_peft_model_state_dict(model)
    saved_adapter=load_file(str(location/'adapter/adapter_model.safetensors'))
    initial_adapter_difference=max(float((saved_adapter[k]-restored_adapter[k].detach().cpu()).abs().max()) for k in saved_adapter)
    original_optimizer=state['optimizer']['state']
    restored_optimizer=optimizer.state_dict()['state']
    optimizer_difference=max(float((original_optimizer[k][field]-restored_optimizer[k][field].cpu()).abs().max())
                             for k in original_optimizer for field in ('exp_avg','exp_avg_sq'))
    if initial_adapter_difference or optimizer_difference or name_differences:
        raise RuntimeError('Adapter or optimizer tensor restore is not exact')
    del restored_adapter,saved_adapter,original_optimizer,restored_optimizer
    if len(optimizer.state)!=len(named) or min(float(s['step']) for s in optimizer.state.values())!=2:
        raise RuntimeError('Recovery optimizer state is incomplete')
    random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng']); del state
    replay=[]; resumed_norms=[]
    with ThreadPoolExecutor(max_workers=8) as readers:
        for step in (3,4):
            with ThreadPoolExecutor(max_workers=1) as features:
                futures=[features.submit(collate_cpu,processor,[short[i] for i in group],readers) for group in groups]
                event=update(model,optimizer,named,groups,short,futures,1e-4)
                replay.append(event['loss']); resumed_norms.append(event['gradient_norm'])
    model.save_pretrained(str(location/'restored_step4'))
    expected=load_file(str(location/'expected_step4/adapter_model.safetensors'))
    actual=load_file(str(location/'restored_step4/adapter_model.safetensors'))
    differences=sorted([(float((expected[k]-actual[k]).abs().max()),k) for k in expected],reverse=True)
    difference=differences[0][0]
    diagnostic={'losses':losses,'resumed_losses':replay,'gradient_norms':norms,'resumed_gradient_norms':resumed_norms,
                'initial_adapter_difference':initial_adapter_difference,'optimizer_restore_difference':optimizer_difference,
                'parameter_name_mismatches':len(name_differences),
                'name_examples':name_differences[:10],'max_adapter_difference':difference,'top_differences':differences[:10]}
    write_json(ROOT/'smoke_diagnostic.json',diagnostic); commit()
    if difference>1e-6 or any(abs(a-b)>1e-5 for a,b in zip(losses[2:],replay)):
        raise RuntimeError(f'Resumed updates differ: {difference}')
    result={'resume_passed':True,'optimizer_states':len(optimizer.state),'trainable_tensors':len(named),
            'optimizer_step':min(float(s['step']) for s in optimizer.state.values()),'losses':losses,
            'resumed_losses':replay,'max_adapter_difference':difference}
    write_json(ROOT/'smoke.json',result); commit(); return result


def train(commit, schedule_score, budget_seconds=20*3600, schedule_baseline=None):
    import numpy as np
    import torch
    from transformers import AutoProcessor
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic=True
    gc.collect(); torch.cuda.empty_cache()
    torch.set_num_threads(8)
    if 'L40S' not in torch.cuda.get_device_name(): raise RuntimeError('Expected L40S')
    report,rows=read_data(); benchmark=json.loads((ROOT/'benchmark.json').read_text()); policy={**benchmark['selected_policy'],'padded_decoder_tokens':8192}
    plans=[plan_epoch(rows,e,policy) for e in range(5)]; total_steps=sum(map(len,plans))
    signature={'revision':base.REVISION,'cache_sha256':report['cache_sha256'],'train_records':report['official_train_records'],
               'epochs':5,'policy':policy,'rank':32,'alpha':64,'lora_dropout':.05,'targets':TARGETS,'base_dtype':'bfloat16',
               'adapter_dtype':'float32','compute_dtype':'bfloat16','optimizer':'fused_adamw','betas':[.9,.999],
               'weight_decay':.01,'peak_lr':1e-4,'warmup_steps':min(1000,max(100,int(total_steps*.03))),
               'gradient_clip':1.,'seed':SEED,'dev1000_every':1000,'full_dev_every_epoch':True,
               'early_stopping':False,'total_steps':total_steps,'steps_per_epoch':list(map(len,plans)),
               'deterministic_gpu':True,'worker_sha256':sha256(__file__),'schema':1,
               'baseline_full_execution':'parallel_l40s_zero_adapter' if schedule_baseline else 'synchronous'}
    out=ROOT/'training'; out.mkdir(exist_ok=True)
    config=out/'config.json'
    latest=out/'latest.json'; record=json.loads(latest.read_text()) if latest.exists() else None
    if config.exists() and json.loads(config.read_text())!=signature:
        previous=json.loads(config.read_text())
        differences={key for key in set(previous)|set(signature) if previous.get(key)!=signature.get(key)}
        proof=json.loads((ROOT/'eval_profile.json').read_text()) if (ROOT/'eval_profile.json').exists() else {}
        progress=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else {}
        if (not schedule_baseline or not record or record['step']!=0 or progress.get('step',0)!=0
                or differences-{'worker_sha256','baseline_full_execution'}
                or not proof.get('all_adapter_B_zero') or not proof.get('identical_outputs_and_cap_flags')
                or not (out/'baseline_handoff_authorized.json').exists()
                or ((out/'events.jsonl').exists() and (out/'events.jsonl').stat().st_size)):
            raise RuntimeError('Resume training recipe or code differs')
        write_json(out/'config_before_parallel_baseline.json',previous)
        write_json(out/'code_migration.json',{'previous_worker_sha256':previous['worker_sha256'],
                   'worker_sha256':signature['worker_sha256'],'optimizer_step':0,
                   'changed_fields':sorted(differences),'training_math_and_five_epoch_recipe_unchanged':True,
                   'reason':'Complete the exact zero-adapter baseline on another L40S while optimizer training starts',
                   'parity_proof':proof})
    write_json(config,signature)
    if record and record['state']=='complete' and record['completed_epochs']==5:
        return json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else record
    checkpoint=out/record['checkpoint'] if record else None
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model,processor,named=load_model(checkpoint/'adapter' if checkpoint else None,checkpointing=policy['checkpointing'])
    inference_processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
    optimizer=make_optimizer(named); step=epoch=cursor=0; epoch_loss=epoch_tokens=0; jobs={}
    if checkpoint:
        if sha256(checkpoint/'adapter/adapter_model.safetensors')!=record['adapter_sha256'] or sha256(checkpoint/'trainer.pt')!=record['trainer_sha256']:
            raise RuntimeError('Recovery checkpoint hashes differ')
        saved=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
        if saved['parameter_names']!=[n for n,_ in named]:
            raise RuntimeError('Optimizer parameter order changed')
        optimizer.load_state_dict(saved['optimizer']); step,epoch,cursor=(saved[k] for k in ('step','epoch','cursor'))
        epoch_loss,epoch_tokens=saved['epoch_loss'],saved['epoch_tokens']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if step and (len(optimizer.state)!=len(named) or min(float(s['step']) for s in optimizer.state.values())!=step):
            raise RuntimeError('Incomplete optimizer recovery')
        del saved
        print(json.dumps({'event':'resume_verified','step':step,'epoch':epoch,'cursor':cursor,'optimizer_states':len(optimizer.state)}),flush=True)
    jobs_path=ROOT/'evaluation_jobs.json'
    if jobs_path.exists(): jobs=json.loads(jobs_path.read_text())
    events=out/'events.jsonl'
    if events.exists():
        lines=events.read_text().splitlines(); keep=[line for line in lines if json.loads(line)['step']<=step]
        if len(keep)!=len(lines):
            (out/f'uncommitted_events_{time.time_ns()}.jsonl').write_text('\n'.join(lines[len(keep):])+'\n')
            events.write_text('\n'.join(keep)+'\n')
    started=time.monotonic(); deadline=started+budget_seconds
    def save(reason):
        name=f'checkpoint_{step:06d}_e{epoch:02d}_c{cursor:06d}'
        destination=out/name
        if not destination.exists():
            pending=out/(name+'.next')
            if pending.exists(): shutil.rmtree(pending)
            pending.mkdir(); model.save_pretrained(str(pending/'adapter'))
            torch.save({'optimizer':optimizer.state_dict(),'step':step,'epoch':epoch,'cursor':cursor,
                        'epoch_loss':epoch_loss,'epoch_tokens':epoch_tokens,'python_rng':random.getstate(),
                        'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                        'parameter_names':[n for n,_ in named]},pending/'trainer.pt')
            pending.rename(destination)
        state={'state':reason,'step':step,'epoch_index':epoch,'completed_epochs':epoch,'cursor':cursor,
               'max_epochs':5,'target_steps':total_steps,'checkpoint':name,'adapter_sha256':sha256(destination/'adapter/adapter_model.safetensors'),
               'trainer_sha256':sha256(destination/'trainer.pt'),'trainable_parameters':sum(p.numel() for _,p in named),
               'gpu':torch.cuda.get_device_name(),'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
               'updated_utc':datetime.now(timezone.utc).isoformat()}
        write_json(latest,state); commit()
        old=sorted(p for p in out.glob('checkpoint_*') if p.is_dir() and not p.name.endswith('.next'))
        for previous in old[:-2]: shutil.rmtree(previous)
        commit(); return state
    def evaluate(tag,limit):
        if tag in jobs: return
        snapshot=ROOT/'snapshots'/f'step_{step:06d}'/'adapter'
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        if not snapshot.exists(): model.save_pretrained(str(snapshot)); commit()
        state={'tag':tag,'step':step,'epoch':epoch+1 if cursor==len(plans[epoch]) else epoch,
               'limit':limit,'snapshot':str(snapshot),'adapter_sha256':sha256(snapshot/'adapter_model.safetensors')}
        folder=ROOT/'evaluations'/tag; folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'snapshot.json',state); commit()
        decode_model(commit,model,inference_processor,tag,limit,snapshot,deadline)
        state['score_call_id']=schedule_score(tag,limit)
        jobs[tag]=state; write_json(jobs_path,jobs); commit()
    torch.cuda.reset_peak_memory_stats()
    try:
        if step==0:
            save('baseline'); evaluate('baseline_dev1000',1000)
            if schedule_baseline:
                if 'baseline_full' not in jobs:
                    snapshot=ROOT/'snapshots/step_000000/adapter'
                    folder=ROOT/'evaluations/baseline_full'; folder.mkdir(parents=True,exist_ok=True)
                    state={'tag':'baseline_full','step':0,'epoch':0,'limit':0,'snapshot':str(snapshot),
                           'adapter_sha256':sha256(snapshot/'adapter_model.safetensors'),
                           'execution':'parallel L40S; exactly-zero adapters disabled after parity verification'}
                    write_json(folder/'snapshot.json',state); commit()
                    state['score_call_id']=schedule_baseline()
                    jobs['baseline_full']=state; write_json(jobs_path,jobs); commit()
            else:
                evaluate('baseline_full',0)
        if step and step%1000==0: evaluate(f'step_{step:06d}_dev1000',1000)
        while epoch<5:
            current=plans[epoch]
            if cursor==len(current):
                coverage=[i for groups in current for group in groups for i in group]
                if len(coverage)!=len(rows) or len(set(coverage))!=len(rows): raise RuntimeError('Epoch coverage is incomplete or duplicated')
                write_json(out/f'epoch_{epoch+1:02d}.json',{'epoch':epoch+1,'step':step,'training_units':len(rows),
                           'unique_recordings':len({r['record_id'] for r in rows}),'online_token_nll':epoch_loss/epoch_tokens,
                           'seen_every_unit_once':True,'eval_tag':f'epoch_{epoch+1:02d}_full'})
                save('epoch_end'); evaluate(f'epoch_{epoch+1:02d}_full',0)
                epoch+=1; cursor=0; epoch_loss=epoch_tokens=0; save('training' if epoch<5 else 'complete')
                continue
            with ThreadPoolExecutor(max_workers=8) as readers,ThreadPoolExecutor(max_workers=1) as features,Utilization() as utilization:
                queue=deque(); next_cursor=cursor
                def fill():
                    nonlocal next_cursor
                    while next_cursor<len(current) and len(queue)<2:
                        groups=current[next_cursor]
                        futures=[features.submit(collate_cpu,processor,[rows[i] for i in group],readers) for group in groups]
                        queue.append((next_cursor,groups,futures)); next_cursor+=1
                fill()
                while queue:
                    index,groups,futures=queue.popleft()
                    if index!=cursor: raise RuntimeError('Prefetch cursor differs from optimizer cursor')
                    tick=time.monotonic()
                    lr=learning_rate(step+1,total_steps,peak=1e-4,warmup=signature['warmup_steps'],floor=.1)
                    value=update(model,optimizer,named,groups,rows,futures,lr)
                    step+=1; cursor+=1; epoch_loss+=value['loss']*value['tokens']; epoch_tokens+=value['tokens']
                    lengths=[float(rows[i]['duration']) for group in groups for i in group]
                    padded=sum(len(group)*max(float(rows[i]['duration']) for i in group) for group in groups)
                    event={'step':step,'epoch_index':epoch,'epoch_fraction':epoch+cursor/len(current),'cursor':cursor,
                           'lr':lr,'records':len(lengths),'microbatch_sizes':list(map(len,groups)),
                           'duration_bins':[sum(a<d<=b for d in lengths) for a,b in ((0,3),(3,8),(8,20),(20,185))],
                           'padding_efficiency':sum(lengths)/padded,'update_seconds':time.monotonic()-tick,
                           'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'gpu_utilization':utilization.report(),**value}
                    with events.open('a') as stream: stream.write(json.dumps(event)+'\n')
                    if step<=5 or step%25==0:
                        write_json(out/'progress.json',event); commit(); print(json.dumps({'event':'optimizer_update',**event}),flush=True)
                    if step%100==0: save('training')
                    if step%1000==0:
                        save('evaluation'); evaluate(f'step_{step:06d}_dev1000',1000)
                    if time.monotonic()>deadline:
                        result=save('time_slice'); write_json(out/'result.json',result); commit(); return result
                    fill()
    except EvaluationSlice:
        result=save('time_slice'); write_json(out/'result.json',result); commit(); return result
    result=save('complete'); result['evaluation_jobs']=jobs; result['completed_epochs']=5
    write_json(out/'result.json',result); commit(); return result


def generation_smoke(commit):
    from transformers import AutoProcessor
    snapshot=ROOT/'smoke/restored_step4'
    model,_,_=load_model(snapshot,training=False)
    processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
    sampled=decode_model(commit,model,processor,'smoke_dev32',32,snapshot)
    longest=decode_model(commit,model,processor,'smoke_longest1',-1,snapshot)
    return {'dev32':sampled,'longest':longest}


def export_and_decode(commit, epoch):
    import torch
    from transformers import AutoProcessor,CohereAsrForConditionalGeneration
    tag='baseline_full' if epoch==0 else f'epoch_{epoch:02d}_full'
    info=json.loads((ROOT/'evaluations'/tag/'snapshot.json').read_text())
    folder=ROOT/'merged'/f'epoch_{epoch:02d}'
    folder.parent.mkdir(exist_ok=True)
    if not (folder/'export.json').exists():
        model,_,_=load_model(Path(info['snapshot']),training=False)
        model=model.merge_and_unload(safe_merge=True)
        if any('lora_' in name for name,_ in model.named_parameters()): raise RuntimeError('Adapters were not fully merged')
        folder.mkdir(exist_ok=True); model.save_pretrained(str(folder),max_shard_size='12GB')
        AutoProcessor.from_pretrained(str(MODEL),local_files_only=True).save_pretrained(str(folder))
        write_json(folder/'export.json',{'epoch':epoch,'source_adapter':info,'weights_sha256':sha256(folder/'model.safetensors')})
        commit()
    else:
        model=CohereAsrForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,
                                                              dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
    decoded=decode_model(commit,model,processor,f'merged_epoch_{epoch:02d}_full',0,folder,merged=True)
    return {'epoch':epoch,'weights':str(folder),'tag':f'merged_epoch_{epoch:02d}_full','decode':decoded}
