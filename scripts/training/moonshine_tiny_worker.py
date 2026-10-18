"""Modal-only training and CPU qualification of original Moonshine Tiny (27.1M)."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import wave

from moonshine_tiny_utils import SEED,key,plan_epoch

ROOT=Path('/runs/experiments/moonshine_tiny_20261016_v1')
MODEL=Path('/tiny/moonshine-tiny')
MODEL_ID='moonshine-ai/moonshine-tiny'
REVISION='390624ed33d594443aa4aa221f5b9f283b545b5a'
HUMAN=Path('/runs/experiments/cohere_lora_20261014_v1/data/train.jsonl')
DEV=Path('/source/SAPC2-train-dev/manifest/Dev.csv')


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.next')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); pending.replace(path)


def read_audio(row):
    import numpy as np
    with wave.open(str(row['audio_filepath']),'rb') as stream:
        if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(16000,1,2):
            raise RuntimeError('Invalid WAV '+row['id'])
        start=int(row.get('offset_samples',0)); count=int(row.get('sample_count',stream.getnframes()-start))
        stream.setpos(start); pcm=stream.readframes(count)
    audio=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768.
    if len(audio)!=count or abs(count/16000-float(row['duration']))>.03:
        raise RuntimeError('Truncated/mismatched audio '+row['id'])
    return audio


def dev_rows(limit=0):
    with DEV.open(newline='') as stream: rows=list(csv.DictReader(stream))
    if len(rows)!=47929 or len({r['id'] for r in rows})!=47929: raise RuntimeError('Invalid official Dev')
    if limit: rows=sorted(rows,key=lambda r:key(r['id']))[:limit]
    return [{**r,'audio_filepath':str(Path('/prepared')/r['audio_filepath'])} for r in rows]


def processor_for(folder):
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
    config=json.loads((Path(folder)/'config.json').read_text())
    # The original repository lacks tokenizer_config.json. Bind the tokenizer's
    # special tokens to the model's IDs explicitly before making training labels.
    for name in ('bos','eos','pad'):
        index=config[name+'_token_id']
        setattr(processor.tokenizer,name+'_token',processor.tokenizer.convert_ids_to_tokens(index))
        if getattr(processor.tokenizer,name+'_token_id')!=index: raise RuntimeError('Special-token ID mismatch')
    return processor


def stage(commit):
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    MODEL.mkdir(parents=True,exist_ok=True)
    marker=MODEL/'stage.json'
    if not marker.exists():
        snapshot_download(MODEL_ID,revision=REVISION,local_dir=str(MODEL),allow_patterns=['*.json','*.safetensors'])
        write_json(marker,{'model':MODEL_ID,'revision':REVISION,'weights_sha256':digest(MODEL/'model.safetensors')})
        commit()
    info=json.loads(marker.read_text())
    if info['revision']!=REVISION or digest(MODEL/'model.safetensors')!=info['weights_sha256']:
        raise RuntimeError('Pinned Tiny model changed')
    folder=ROOT/'data'; folder.mkdir(parents=True,exist_ok=True)
    source_report=json.loads(HUMAN.with_name('report.json').read_text())
    if digest(HUMAN)!=source_report['cache_sha256']: raise RuntimeError('Audited human Train cache changed')
    signature={'model':info,'human_cache_sha256':source_report['cache_sha256'],'dev_sha256':digest(DEV),'schema':1}
    report_path=folder/'report.json'
    if report_path.exists():
        previous=json.loads(report_path.read_text())
        if previous['signature']!=signature or digest(folder/'human.jsonl')!=previous['cache_sha256']:
            raise RuntimeError('Tiny data provenance changed')
        return previous
    processor=processor_for(MODEL)
    speakers={r['speaker'] for r in dev_rows()}; seen=set(); train_speakers=set(); hours=0.; max_tokens=0; longest=0.
    pending=folder/'human.jsonl.next'
    with HUMAN.open() as source,pending.open('w') as target:
        for line in source:
            original=json.loads(line); uid=original['record_id']
            if uid in seen: raise RuntimeError('Expected one audited human target per complete recording')
            if original['speaker'] in speakers: raise RuntimeError('Train/Dev speaker leakage')
            if not Path(original['audio_filepath']).is_file(): raise FileNotFoundError(original['audio_filepath'])
            tokens=processor.tokenizer(original['text'],add_special_tokens=False)['input_ids']+[processor.tokenizer.eos_token_id]
            if not tokens or tokens[0]==processor.tokenizer.bos_token_id:
                raise RuntimeError('Unexpected duplicate BOS or empty target')
            row={k:original[k] for k in ('speaker','audio_filepath','duration','text')}
            row.update(id=uid,tokens=tokens,corpus='human',loss_weight=1.)
            target.write(json.dumps(row)+'\n'); seen.add(uid); train_speakers.add(row['speaker'])
            hours+=float(row['duration'])/3600; longest=max(longest,float(row['duration'])); max_tokens=max(max_tokens,len(tokens))
    if len(seen)!=336075 or len(train_speakers)!=875: raise RuntimeError('All official Train recordings must be included')
    pending.replace(folder/'human.jsonl')
    result={'signature':signature,'records':len(seen),'speakers':len(train_speakers),'audio_hours':hours,
            'max_duration':longest,'max_tokens':max_tokens,'excluded_records':0,'train_dev_speaker_overlap':0,
            'cache_sha256':digest(folder/'human.jsonl'),'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(report_path,result); commit(); return result


def export_onnx(commit,checkpoint=MODEL,tag='baseline'):
    import torch
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor
    from onnxruntime.quantization import quantize_dynamic,QuantType
    torch.set_num_threads(4)
    folder=ROOT/'exports'/tag; folder.mkdir(parents=True,exist_ok=True)
    source_hash=digest(Path(checkpoint)/'model.safetensors')
    if (folder/'report.json').exists():
        previous=json.loads((folder/'report.json').read_text())
        if previous['source_weights_sha256']!=source_hash: raise RuntimeError('Export source changed')
        return previous
    fp32=folder/'fp32'; int8=folder/'int8'
    processor=processor_for(checkpoint)
    model=ORTModelForSpeechSeq2Seq.from_pretrained(str(checkpoint),export=True,use_cache=True,
                provider='CPUExecutionProvider',use_io_binding=False,local_files_only=True)
    model.save_pretrained(fp32); processor.save_pretrained(fp32)
    int8.mkdir(exist_ok=True)
    for path in fp32.iterdir():
        if path.suffix=='.onnx':
            quantize_dynamic(str(path),str(int8/path.name),weight_type=QuantType.QInt8,
                             per_channel=True,op_types_to_quantize=['MatMul','Gemm'])
        elif path.is_file(): shutil.copy2(path,int8/path.name)
    result={'state':'exported','source_weights_sha256':source_hash,'fp32':str(fp32),'int8':str(int8),
            'files':{str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='report.json'}}
    write_json(folder/'report.json',result); commit(); return result


def quick_scores(rows,texts):
    import quick_dev_eval as quick
    from normalize_hyp import normalize_text
    totals=[0,0,0,0]
    for row,text in zip(rows,texts):
        hyp=normalize_text(text)
        refs=[row['norm_text_with_disfluency'],row['norm_text_without_disfluency']]
        we,wn=quick.score_pair(hyp,refs); ce,cn=quick.score_pair(hyp,refs,chars=True)
        totals=[x+y for x,y in zip(totals,(we,wn,ce,cn))]
    return {'records':len(rows),'wer':totals[0]/totals[1],'cer':totals[2]/totals[3],
            'empty_outputs':sum(not t.strip() for t in texts),'scoring':'quick competition-normalized two-reference edit distance; not SCTK'}


def cpu_probe(commit,tag='baseline',count=100):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    export=ROOT/'exports'/tag
    selected=dev_rows(count)
    # Add the longest Dev recording explicitly without skewing the random-sample projection.
    longest=max(dev_rows(),key=lambda r:float(r['duration']))
    streaming=Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    paced_floor=sum(float(r['duration']) for r in csv.DictReader(streaming.open())) if streaming.exists() else None
    profiles=[]
    for precision,interval in [('fp32',2),('int8',2),('int8',4)]:
        work=export/f'probe_{precision}_{interval}'; work.mkdir(parents=True,exist_ok=True)
        target=work/'checkpoint'
        if not target.exists(): target.symlink_to(export/precision,target_is_directory=True)
        shutil.copy2('/app/tiny_submission/model.py',work/'model.py')
        os.environ['SAPC_TINY_PARTIAL_SECONDS']=str(interval); os.environ['SAPC_TINY_THREADS']='1'
        spec=importlib.util.spec_from_file_location('tiny_cpu_submission',work/'model.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        tick=time.monotonic(); model=module.Model(); startup=time.monotonic()-tick
        durations=[]; texts=[]; first=[]
        for index,row in enumerate(selected):
            audio=read_audio(row); events=[]; model.reset(); model.set_partial_callback(events.append)
            tick=time.monotonic()
            for start in range(0,len(audio),1600): model.accept_chunk(audio[start:start+1600])
            text=model.input_finished(); elapsed=time.monotonic()-tick
            if model.input_finished()!=text: raise RuntimeError('Non-idempotent EOF')
            durations.append(elapsed); texts.append(text); first.append(bool(events))
            if (index+1)%20==0: print(json.dumps({'event':'cpu_probe','precision':precision,'interval':interval,'completed':index+1,'records':count}),flush=True)
        audio=read_audio(longest); model.reset(); model.set_partial_callback(lambda text:None)
        tick=time.monotonic()
        for start in range(0,len(audio),1600): model.accept_chunk(audio[start:start+1600])
        long_text=model.input_finished(); long_time=time.monotonic()-tick
        result={'precision':precision,'partial_interval_seconds':interval,'threads':1,'startup_seconds':startup,
                'sample_compute_seconds':sum(durations),'mean_file_compute_seconds':float(np.mean(durations)),
                'single_worker_full_dev_projection_seconds':float(np.mean(durations))*47929,
                'projection_is_not_measured_full_run':True,'streaming_audio_wall_time_floor_seconds':paced_floor,
                'longest_record':{'id':longest['id'],'duration':float(longest['duration']),'compute_seconds':long_time,'nonempty':bool(long_text)},
                'partials_observed':sum(first),'accuracy':quick_scores(selected,texts)}
        profiles.append(result); write_json(export/'cpu_probe.json',{'state':'running','profiles':profiles}); commit()
        del model; gc.collect()
    report={'state':'complete','records':count,'profiles':profiles,'cpu_count':os.cpu_count(),
            'required_submission_seconds':15000,'measured_full_dev_cpu_completion':False,
            'same_policy_in_both_ingestion_passes':True}
    write_json(export/'cpu_probe.json',report); commit(); return report


def training_rows():
    report=json.loads((ROOT/'data/report.json').read_text())
    path=ROOT/'data/human.jsonl'
    if digest(path)!=report['cache_sha256']: raise RuntimeError('Training cache changed')
    return report,[json.loads(line) for line in path.open()]


def load_gpu_model(checkpoint=MODEL):
    import torch
    from transformers import MoonshineForConditionalGeneration
    if not torch.cuda.is_available() or not any(name in torch.cuda.get_device_name() for name in ('L4','L40S')):
        raise RuntimeError('Expected a BF16-capable Modal L4 or L40S')
    if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 support is required')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    model=MoonshineForConditionalGeneration.from_pretrained(str(checkpoint),local_files_only=True,
                torch_dtype=torch.float32,attn_implementation='sdpa').to('cuda')
    model.config.use_cache=False
    if sum(p.numel() for p in model.parameters())!=27092736 or not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Expected full fine-tuning of all 27,092,736 parameters')
    return model,processor_for(checkpoint)


def collate_cpu(processor,rows,readers):
    import numpy as np
    import torch
    audio=list(readers.map(read_audio,rows))
    audio=[np.pad(a,(0,max(0,1280-len(a)))) for a in audio]
    inputs=processor(audio,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
    width=max(len(r['tokens']) for r in rows)
    labels=torch.full((len(rows),width),-100,dtype=torch.long)
    for index,row in enumerate(rows): labels[index,:len(row['tokens'])]=torch.tensor(row['tokens'])
    # PAD == EOS in this model. Mask by actual sequence lengths, never token ID.
    decoder=torch.full_like(labels,2); decoder[:,0]=1
    if width>1: decoder[:,1:]=labels[:,:-1].masked_fill(labels[:,:-1]==-100,2)
    mask=torch.ones_like(decoder)
    if width>1: mask[:,1:]=(labels[:,:-1]!=-100).long()
    return {**inputs,'decoder_input_ids':decoder,'decoder_attention_mask':mask,'labels':labels}


def loss_for(model,batch):
    import torch
    inputs={k:v.to('cuda',non_blocking=True) for k,v in batch.items() if k!='labels'}
    labels=batch['labels'].to('cuda',non_blocking=True)
    # Explicit alignment avoids dependency-version changes to seq2seq .loss:
    # BOS + previous labels predicts the unshifted current label, including EOS.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=model(**inputs,use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100)


def optimizer_for(model):
    import torch
    return torch.optim.AdamW(model.parameters(),lr=5e-5,betas=(.9,.98),weight_decay=.01,fused=True)


class Utilization:
    def __enter__(self):
        import threading
        import pynvml
        pynvml.nvmlInit(); handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.values=[]; self.stop=threading.Event()
        def sample():
            while not self.stop.is_set():
                self.values.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                self.stop.wait(.2)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start(); return self

    def __exit__(self,*args):
        self.stop.set(); self.thread.join()

    def summary(self):
        return {'samples':len(self.values),'mean_percent':sum(self.values)/len(self.values) if self.values else None,
                'max_percent':max(self.values) if self.values else None}


def benchmark_gpu(commit):
    import torch
    report,rows=training_rows()
    policies=[dict(max_items=n,padded_seconds=p,attention_cost=60000,decoder_tokens=t,accumulation=2)
              for n,p,t in ((128,768,16384),(256,1536,32768),(384,2304,49152))]
    results=[]
    for policy in policies:
        random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        model,processor=load_gpu_model(); optimizer=optimizer_for(model); cases={}
        pools={'short':[r for r in rows if float(r['duration'])<=3],
               'regular':[r for r in rows if 3<float(r['duration'])<=8],
               'long':[r for r in rows if 20<float(r['duration'])<=40],
               'longest':[max(rows,key=lambda r:float(r['duration']))]}
        with ThreadPoolExecutor(max_workers=12) as readers:
            for name,candidates in pools.items():
                subset=candidates[:max(4096,policy['max_items'])] if name!='longest' else candidates
                plan=plan_epoch(subset,0,policy)
                indices=max((group for update in plan for group in update),key=len)
                selected=[subset[i] for i in indices]
                batch=collate_cpu(processor,selected,readers)
                loss=None
                try:
                    torch.cuda.reset_peak_memory_stats()
                    with Utilization() as utilization:
                        elapsed=0.
                        for repeat in range(3):
                            optimizer.zero_grad(set_to_none=True); tick=time.monotonic()
                            loss=loss_for(model,batch); loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                            optimizer.step(); torch.cuda.synchronize()
                            if repeat: elapsed+=time.monotonic()-tick
                    cases[name]={'state':'passed','records':len(selected),'seconds':elapsed/2,
                        'records_per_second':2*len(selected)/elapsed,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
                        'loss':float(loss.detach()),'utilization':utilization.summary()}
                except torch.cuda.OutOfMemoryError:
                    cases[name]={'state':'oom','records':len(selected)}
                finally:
                    del batch,loss; optimizer.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
                print(json.dumps({'event':'tiny_gpu_benchmark','policy':policy,'case':name,'result':cases[name]}),flush=True)
        results.append({'policy':policy,'cases':cases})
        write_json(ROOT/'gpu_benchmark.json',{'state':'running','results':results}); commit()
        del model,optimizer,processor; gc.collect(); torch.cuda.empty_cache()
    memory_limit=torch.cuda.get_device_properties(0).total_memory/1e9*.90
    eligible=[r for r in results if all(c['state']=='passed' and c['peak_gpu_gb']<memory_limit for c in r['cases'].values())]
    if not eligible: raise RuntimeError('No safe complete-recording batch policy on this GPU')
    winner=max(eligible,key=lambda r:r['cases']['regular']['records_per_second'])
    result={'state':'complete','results':results,'selected_policy':winner['policy'],
            'gpu':torch.cuda.get_device_name(),'records':report['records'],'parameters':27092736}
    write_json(ROOT/'gpu_benchmark.json',result); commit(); return result


def recovery_smoke(commit):
    import copy
    import numpy as np
    import torch
    _,rows=training_rows(); selected=sorted([r for r in rows if float(r['duration'])<6],key=lambda r:key(r['id']))[:16]
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model,processor=load_gpu_model(); optimizer=optimizer_for(model)
    with ThreadPoolExecutor(max_workers=8) as readers:
        batch=collate_cpu(processor,selected,readers)
    def advance(net,opt):
        opt.zero_grad(set_to_none=True); loss=loss_for(net,batch); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True); opt.step()
        return float(loss.detach())
    losses=[advance(model,optimizer) for _ in range(2)]
    saved={'model':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
           'optimizer':copy.deepcopy(optimizer.state_dict()),'python_rng':random.getstate(),
           'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
    path=ROOT/'smoke/trainer.pt'; path.parent.mkdir(exist_ok=True); torch.save(saved,path); commit()
    losses.extend(advance(model,optimizer) for _ in range(2))
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    del model,optimizer,saved; gc.collect(); torch.cuda.empty_cache()
    recovered=torch.load(path,map_location='cpu',weights_only=False)
    model,_=load_gpu_model(); model.load_state_dict(recovered['model']); optimizer=optimizer_for(model)
    optimizer.load_state_dict(recovered['optimizer'])
    random.setstate(recovered['python_rng']); np.random.set_state(recovered['numpy_rng'])
    torch.set_rng_state(recovered['torch_rng']); torch.cuda.set_rng_state_all(recovered['cuda_rng'])
    replay=[advance(model,optimizer) for _ in range(2)]
    if replay!=losses[2:] or any(not torch.equal(expected[k],v.detach().cpu()) for k,v in model.state_dict().items()):
        raise RuntimeError('Optimizer/RNG replay differs')
    result={'state':'passed','optimizer_step':4,'exact_optimizer_rng_weights_replay':True,'losses':losses,
            'parameters':sum(p.numel() for p in model.parameters()),'gpu':torch.cuda.get_device_name()}
    write_json(ROOT/'smoke/report.json',result); commit(); return result


def save_weights(model,processor,destination):
    if destination.exists(): return
    pending=destination.with_name(destination.name+'.next')
    if pending.exists(): shutil.rmtree(pending)
    pending.mkdir(parents=True)
    previous=model.config.use_cache; model.config.use_cache=True
    try: model.save_pretrained(pending,safe_serialization=True); processor.save_pretrained(pending)
    finally: model.config.use_cache=previous
    pending.rename(destination)


def decode_dev(commit,model,processor,checkpoint,tag,limit=0):
    """Decode every audio sample in bounded 20-second units, with resumable logs."""
    import torch
    rows=dev_rows(limit); folder=ROOT/'evaluations'/tag/('full' if not limit else f'sample_{limit}')
    folder.mkdir(parents=True,exist_ok=True)
    config={'model':MODEL_ID,'revision':REVISION,'weights_sha256':digest(Path(checkpoint)/'model.safetensors'),
            'records':len(rows),'manifest_sha256':digest(DEV),'segment_seconds':20,
            'decode':'greedy BF16 CUDA, 512-token safety ceiling; bounded outputs retained',
            'note':'GPU final-window accuracy; separate CPU wrapper qualification includes real partials'}
    if (folder/'config.json').exists() and json.loads((folder/'config.json').read_text())!=config:
        raise RuntimeError('Evaluation weights or protocol changed')
    write_json(folder/'config.json',config)
    units=[]; counts={}
    for row in rows:
        samples=round(float(row['duration'])*16000); count=math.ceil(samples/320000); counts[row['id']]=count
        for index,start in enumerate(range(0,samples,320000)):
            length=min(320000,samples-start)
            units.append({**row,'index':index,'offset_samples':start,'sample_count':length,'duration':length/16000})
    path=folder/'chunks.jsonl'; done={}
    if path.exists():
        data=path.read_bytes()
        if data and not data.endswith(b'\n'): path.write_bytes(data[:data.rfind(b'\n')+1])
        for line in path.open():
            value=json.loads(line); uid=(value['id'],value['index'])
            if uid in done: raise RuntimeError('Duplicate decoded unit')
            done[uid]=value
    valid={(u['id'],u['index']) for u in units}
    if not set(done)<=valid: raise RuntimeError('Unexpected decoded record')
    pending=sorted([u for u in units if (u['id'],u['index']) not in done],key=lambda r:(r['duration'],r['id']))
    model.eval(); started=time.monotonic(); initial=len(done)
    with ThreadPoolExecutor(max_workers=12) as readers:
        cursor=0
        while cursor<len(pending):
            batch=[]
            while cursor<len(pending):
                item=pending[cursor]
                if batch and (len(batch)>=64 or (len(batch)+1)*float(item['duration'])>640): break
                batch.append(item); cursor+=1
            audio=list(readers.map(read_audio,batch))
            inputs=processor(audio,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt').to('cuda')
            cap=max(24,min(512,math.ceil(max(float(r['duration']) for r in batch)*10)+16))
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                tokens=model.generate(**inputs,max_new_tokens=cap,do_sample=False,num_beams=1,use_cache=True)
            texts=processor.batch_decode(tokens,skip_special_tokens=True)
            records=[{'id':r['id'],'index':r['index'],'text':text.strip()} for r,text in zip(batch,texts)]
            with path.open('a') as stream:
                for record in records: stream.write(json.dumps(record)+'\n'); done[(record['id'],record['index'])]=record
                stream.flush(); os.fsync(stream.fileno())
            if len(done)%256<len(batch) or cursor==len(pending):
                progress={'state':'decoded' if len(done)==len(units) else 'decoding','tag':tag,
                          'completed_units':len(done),'total_units':len(units),'records':len(rows),
                          'units_per_second':(len(done)-initial)/max(.001,time.monotonic()-started)}
                write_json(folder/'progress.json',progress); commit()
                print(json.dumps({'event':'tiny_dev_decode',**progress}),flush=True)
    if len(done)!=len(units): raise RuntimeError('Incomplete Dev audio coverage')
    with (folder/'segments.jsonl').open('w') as stream:
        for row in rows:
            text=' '.join(done[(row['id'],i)]['text'] for i in range(counts[row['id']])).strip()
            stream.write(json.dumps({'id':row['id'],'index':0,'text':text})+'\n')
    commit(); model.train(); return {'state':'decoded','records':len(rows),'tag':tag,'limit':limit}


def score_dev(commit,tag,limit):
    import glm_asr_nano_dev_worker as official
    official.MODEL_ID=MODEL_ID; official.OUT_ROOT=ROOT/'evaluations'/tag
    return official.score(commit,limit)


def run_training(commit,schedule_score,max_epochs=5,budget_seconds=19*3600):
    import numpy as np
    import torch
    report,rows=training_rows(); directory=ROOT/'training/human'; directory.mkdir(parents=True,exist_ok=True)
    policy=json.loads((ROOT/'gpu_benchmark.json').read_text())['selected_policy']
    plans=[plan_epoch(rows,epoch,policy) for epoch in range(max_epochs)]
    total_steps=sum(map(len,plans))
    config={'model':MODEL_ID,'revision':REVISION,'model_sha256':digest(MODEL/'model.safetensors'),
            'cache_sha256':report['cache_sha256'],'max_epochs':max_epochs,'steps_per_epoch':list(map(len,plans)),
            'total_steps':total_steps,'policy':policy,'peak_lr':5e-5,'warmup_steps':max(100,int(total_steps*.05)),
            'adamw_betas':[.9,.98],'weight_decay':.01,'grad_clip':1.,'precision':'FP32 weights/moments, BF16 autocast',
            'loss':'explicit aligned CE; valid target tokens including EOS; PAD positions masked by length',
            'worker_sha256':digest(__file__),'seed':SEED}
    path=directory/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        previous=json.loads(path.read_text())
        marker=ROOT/'l4_handoff.json'
        migration=json.loads(marker.read_text()) if marker.exists() else {}
        saved_latest=json.loads((directory/'latest.json').read_text())
        if (migration.get('previous_worker_sha256')!=previous['worker_sha256']
                or migration.get('new_worker_sha256')!=config['worker_sha256']
                or migration.get('optimizer_step')!=0 or saved_latest['step']!=0
                or saved_latest['epoch_index']!=0 or saved_latest['cursor']!=0
                or previous['cache_sha256']!=config['cache_sha256']
                or previous['model_sha256']!=config['model_sha256']):
            raise RuntimeError('Training recipe changed on resume without an exact step-zero handoff')
        write_json(directory/'config_before_l4_handoff.json',previous)
    write_json(path,config)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    latest=json.loads((directory/'latest.json').read_text()) if (directory/'latest.json').exists() else None
    if latest and latest['state']=='complete': return latest
    checkpoint=directory/latest['checkpoint'] if latest else MODEL
    model,processor=load_gpu_model(checkpoint); optimizer=optimizer_for(model)
    epoch=cursor=step=0; epoch_nll=0.; epoch_tokens=0; pending_evaluation=None
    if latest:
        if digest(checkpoint/'model.safetensors')!=latest['weights_sha256'] or digest(checkpoint/'trainer.pt')!=latest['trainer_sha256']:
            raise RuntimeError('Recovery checkpoint hashes differ')
        saved=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
        optimizer.load_state_dict(saved['optimizer']); epoch=saved['epoch']; cursor=saved['cursor']; step=saved['step']
        epoch_nll=saved['epoch_nll']; epoch_tokens=saved['epoch_tokens']; pending_evaluation=saved['pending_evaluation']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng']); del saved
    jobs_path=ROOT/'evaluation_jobs.json'
    jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    def checkpoint_now(state='training'):
        name=f'checkpoint_{step:06d}_{time.time_ns()}'; destination=directory/name
        # Unique immutable generations avoid a rename gap in the checkpoint
        # referenced by latest.json, including repeated evaluation boundaries.
        pending=directory/(name+'.next')
        if pending.exists(): shutil.rmtree(pending)
        save_weights(model,processor,pending/'model')
        for p in list((pending/'model').iterdir()): p.rename(pending/p.name)
        (pending/'model').rmdir()
        saved={'optimizer':optimizer.state_dict(),'epoch':epoch,'cursor':cursor,'step':step,
               'epoch_nll':epoch_nll,'epoch_tokens':epoch_tokens,'pending_evaluation':pending_evaluation,
               'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
               'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
        torch.save(saved,pending/'trainer.pt')
        pending.rename(destination)
        value={'state':state,'step':step,'epoch_index':epoch,'cursor':cursor,'completed_epochs':epoch,
               'checkpoint':name,'weights_sha256':digest(destination/'model.safetensors'),
               'trainer_sha256':digest(destination/'trainer.pt'),'total_steps':total_steps,
               'gpu':torch.cuda.get_device_name(),'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
               'updated_utc':datetime.now(timezone.utc).isoformat()}
        write_json(directory/'latest.json',value); commit()
        retained=sorted(p for p in directory.glob('checkpoint_*') if p.is_dir() and p.name.split('_')[-1].isdigit())
        for folder in retained[:-2]: shutil.rmtree(folder)
        commit(); return value
    def evaluate_boundary(boundary):
        snapshot=ROOT/'snapshots'/f'step_{boundary["step"]:06d}'
        save_weights(model,processor,snapshot); commit()
        targets=[(f'step_{boundary["step"]:06d}_dev1000',1000)]
        if boundary['full']:
            targets.append(('baseline_full' if boundary['step']==0 else f'epoch_{boundary["epoch"]:02d}_full',0))
        for tag,limit in targets:
            decoded=ROOT/'evaluations'/tag/('full' if not limit else f'sample_{limit}')
            if (decoded/'results.json').exists(): continue
            decode_dev(commit,model,processor,snapshot,tag,limit)
            if tag not in jobs:
                jobs[tag]={'score_call_id':schedule_score(tag,limit),'limit':limit,'step':boundary['step'],
                           'epoch':boundary['epoch'],'snapshot':str(snapshot),'weights_sha256':digest(snapshot/'model.safetensors')}
                write_json(jobs_path,jobs); commit()
    if not latest:
        pending_evaluation={'step':0,'epoch':0,'full':True}; checkpoint_now()
    if pending_evaluation:
        evaluate_boundary(pending_evaluation); pending_evaluation=None
    started=time.monotonic(); model.train(); torch.cuda.reset_peak_memory_stats()
    warmup=config['warmup_steps']; last_tick=time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as readers,ThreadPoolExecutor(max_workers=2) as features,Utilization() as utilization:
        while epoch<max_epochs:
            plan=plans[epoch]
            next_features={}
            def submit(index):
                if index<len(plan) and index not in next_features:
                    groups=[[rows[i] for i in group] for group in plan[index]]
                    next_features[index]=[(group,features.submit(collate_cpu,processor,group,readers)) for group in groups]
            submit(cursor); submit(cursor+1)
            while cursor<len(plan):
                groups=next_features.pop(cursor); submit(cursor+2)
                optimizer.zero_grad(set_to_none=True)
                count=sum(len(row['tokens']) for group,_ in groups for row in group)
                next_step=step+1
                lr=5e-5*next_step/warmup if next_step<=warmup else 5e-5*(.05+.95*(1+math.cos(math.pi*(next_step-warmup)/max(1,total_steps-warmup)))/2)
                for group in optimizer.param_groups: group['lr']=lr
                loss_value=0.; waiting=0.; samples=0; update_start=time.monotonic()
                for group,future in groups:
                    tick=time.monotonic(); batch=future.result(); waiting+=time.monotonic()-tick
                    valid=sum(len(row['tokens']) for row in group)
                    loss=loss_for(model,batch)
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite aligned token loss')
                    (loss*(valid/count)).backward(); loss_value+=float(loss.detach())*valid/count; samples+=len(group)
                    del loss,batch
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if any(p.grad is None for p in model.parameters()): raise RuntimeError('A model parameter received no gradient')
                optimizer.step(); torch.cuda.synchronize()
                step+=1; cursor+=1; epoch_nll+=loss_value*count; epoch_tokens+=count
                event={'event':'tiny_optimizer_update','step':step,'epoch':epoch+1,'cursor':cursor,'loss':loss_value,
                       'lr':lr,'gradient_norm':float(norm),'records':samples,'valid_tokens':count,
                       'data_wait_seconds':waiting,'update_seconds':time.monotonic()-update_start,
                       'duration_bins':{label:sum(low<float(r['duration'])<=high for group,_ in groups for r in group)
                                        for label,low,high in (('<=3',0,3),('3-8',3,8),('8-20',8,20),('>20',20,math.inf))},
                       'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
                with (directory/'events.jsonl').open('a') as stream: stream.write(json.dumps(event)+'\n')
                if step%20==0:
                    event['utilization']=utilization.summary(); print(json.dumps(event),flush=True)
                    write_json(directory/'progress.json',event)
                end_epoch=cursor==len(plan)
                if end_epoch:
                    write_json(directory/f'epoch_{epoch+1:02d}.json',{'epoch':epoch+1,'records':len(rows),'step':step,
                               'every_record_once':True,'token_nll':epoch_nll/epoch_tokens})
                    epoch+=1; cursor=0
                if step%1000==0 or end_epoch:
                    pending_evaluation={'step':step,'epoch':epoch,'full':end_epoch}; checkpoint_now()
                    evaluate_boundary(pending_evaluation); pending_evaluation=None
                elif step%100==0: checkpoint_now()
                if end_epoch: epoch_nll=0.; epoch_tokens=0; break
                if time.monotonic()-started>budget_seconds:
                    return checkpoint_now('time_slice')
            if epoch>=max_epochs: break
    return checkpoint_now('complete')
