"""Resource-bounded training of the causal ~1M CTC student on the shared corpus."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from indra_ctc import IndraCTC,Config
from compact_ctc import TextCodec
from compact_ctc_worker import GPUUtilization,minimum_frames,read_rows,sha,write_json
import pretrained_ctc_worker as shared
from moonshine_refinement_utils import learning_rate

ROOT = shared.ROOT.parent/'indra_ctc_1m'
SEED = 20261017


def prepare(commit=lambda:None):
    ROOT.mkdir(parents=True,exist_ok=True)
    folder = ROOT/'data';folder.mkdir(exist_ok=True)
    original = read_rows(shared.ROOT/'data/train.jsonl')
    report = json.loads((shared.ROOT/'data/teacher/targets_report.json').read_text())
    prediction_path = shared.ROOT/'data/teacher/predictions.jsonl'
    target_path = shared.ROOT/'data/teacher/targets.jsonl'
    if sha(prediction_path)!=report['source_prediction_sha256'] or sha(target_path)!=report['targets_sha256']:
        raise ValueError('Shared Cohere provenance changed')
    if sha(shared.ROOT/'data/train.jsonl') != report['train_sha256']:
        raise ValueError('Shared human manifest changed')
    accepted = {r['id'] for r in read_rows(target_path) if r['tokens']}
    predictions = {r['id']:r for r in read_rows(prediction_path) if r['id'] in accepted}
    codec = TextCodec();rows=[];excluded=0;teacher_count=0
    for row in original:
        tokens = codec.encode(row['text'])
        available = (math.floor(row['duration']*100)+1)//2
        if not tokens or minimum_frames(tokens)>available:
            excluded+=1;continue
        teacher = codec.encode(predictions[row['id']]['text']) if row['id'] in predictions else None
        if teacher and minimum_frames(teacher)>available:
            teacher=None
        teacher_count+=bool(teacher)
        rows.append({**row,'tokens':tokens,'teacher_tokens':teacher})
    with (folder/'train.jsonl').open('w') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    audit = {'source_train_sha256':report['train_sha256'],'teacher_report_sha256':sha(shared.ROOT/'data/teacher/targets_report.json'),
             'train_sha256':sha(folder/'train.jsonl'),'records':len(rows),'teacher_records':teacher_count,
             'shared_source_records':len(original),'character_ctc_exclusions':excluded,
             'hours':sum(r['duration'] for r in rows)/3600,'speakers':len({r['speaker'] for r in rows}),
             'feature_cache':'shared pretrained_medium/features_batched; identical audio and frontend',
             'train_dev_speaker_overlap':0,'model':IndraCTC().metadata()}
    write_json(folder/'audit.json',audit);commit();return audit


def forward(model,features,lengths,augment=True):
    features=features.transpose(1,2).cuda(non_blocking=True).float();lengths=lengths.cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits,lengths=model(features,lengths,augment=augment)
    return logits,lengths


def objective(model,rows,features,lengths,teacher_weight=.2):
    logits,lengths=forward(model,features,lengths)
    loss=shared.loss_ctc(logits,lengths,[r['tokens'] for r in rows],0)
    selected=[i for i,r in enumerate(rows) if r['teacher_tokens']]
    if selected and teacher_weight:
        loss=loss+teacher_weight*len(selected)/len(rows)*shared.loss_ctc(
            logits[selected],lengths[selected],[rows[i]['teacher_tokens'] for i in selected],0)
    return loss,len(selected)


def dev_groups(rows):
    """Official CSV durations are strings; pack numerically before GPU decoding."""
    ordered=sorted(rows,key=lambda r:float(r['duration']))
    groups=[];group=[]
    for row in ordered:
        if group and (len(group)>=64 or (len(group)+1)*float(row['duration'])>512):
            groups.append(group);group=[]
        group.append(row)
    if group:groups.append(group)
    return groups


def quick_dev(model,rows,preprocessor):
    import editdistance
    from normalize_hyp import normalize_text
    model.eval();codec=TextCodec();errors=[0,0];denominators=[0,0];empty=0
    groups=dev_groups(rows)
    def read(batch):
        with ThreadPoolExecutor(16) as readers:audio=list(readers.map(shared.read_audio,batch))
        lengths=torch.tensor([len(a) for a in audio])
        return torch.nn.utils.rnn.pad_sequence(audio,batch_first=True).pin_memory(),lengths
    with torch.inference_mode(),ThreadPoolExecutor(1) as pool:
        future=pool.submit(read,groups[0])
        for index,batch in enumerate(groups):
            wave,lengths=future.result()
            if index+1<len(groups):future=pool.submit(read,groups[index+1])
            features,lengths=preprocessor(input_signal=wave.cuda(non_blocking=True),length=lengths.cuda())
            with torch.autocast('cuda',dtype=torch.bfloat16):logits,lengths=model(features.transpose(1,2),lengths)
            ids=logits.argmax(-1).cpu();lengths=lengths.cpu().tolist()
            for row,tokens,n in zip(batch,ids,lengths):
                text=normalize_text(codec.decode(tokens[:n].tolist()));empty+=not text.strip()
                references=[row['norm_text_with_disfluency'],row['norm_text_without_disfluency']]
                for kind in (0,1):
                    hyp=text.split() if kind==0 else list(text)
                    options=[]
                    for ref in references:
                        ref=ref.split() if kind==0 else list(ref)
                        if ref:options.append((min(editdistance.eval(ref,hyp),len(ref)),len(ref)))
                    error,count=min(options,key=lambda pair:pair[0]/pair[1])
                    errors[kind]+=error;denominators[kind]+=count
    model.train()
    return {'wer':errors[0]/denominators[0],'cer':errors[1]/denominators[1],'empty':empty,'records':len(rows),
            'scoring':'quick normalized dual-reference clipped distance; final official CPU streaming SCTK required'}


def benchmark(commit=lambda:None):
    import gc
    if shared.FEATURE_CACHE is None:shared.load_feature_cache()
    torch.set_num_threads(2)
    rows=read_rows(ROOT/'data/train.jsonl')
    rng=random.Random(SEED);rows=rng.sample(rows,min(8192,len(rows)))
    model=IndraCTC().cuda().train();results=[]
    for items,padded in ((256,1024),(512,2048),(1024,4096)):
        policy={'max_items':items,'padded_seconds':padded,'attention_cost':1000000,'accumulation':1}
        plan=shared.update_plan(rows,SEED,**policy)
        useful=0.;measured=None;wait_seconds=0.;index=0
        torch.cuda.reset_peak_memory_stats()
        try:
            with ThreadPoolExecutor(1) as pool,GPUUtilization() as utilization:
                future=pool.submit(shared.load_wave_batch,[rows[i] for i in plan[0][0]])
                while True:
                    batch=[rows[i] for i in plan[index%len(plan)][0]]
                    before=time.monotonic();features,lengths=future.result();wait_seconds+=time.monotonic()-before
                    future=pool.submit(shared.load_wave_batch,[rows[i] for i in plan[(index+1)%len(plan)][0]])
                    model.zero_grad(set_to_none=True)
                    if index==2:measured=time.monotonic()
                    loss,used=objective(model,batch,features,lengths)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    torch.cuda.synchronize()
                    if index>=2:useful+=sum(r['duration'] for r in batch)
                    index+=1
                    if measured and time.monotonic()-measured>=25:break
                result={'policy':policy,'audio_seconds_per_wall_second':useful/(time.monotonic()-measured),
                        'measured_steps':index-2,'data_wait_seconds':wait_seconds,
                        'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,**utilization.summary()}
            results.append(result)
        except torch.cuda.OutOfMemoryError:results.append({'policy':policy,'out_of_memory':True})
        finally:
            model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        print(json.dumps(results[-1]),flush=True)
    valid=[r for r in results if not r.get('out_of_memory') and r['gpu_utilization_recent_mean_percent']>=60]
    report={'candidates':results,'selected':max(valid,key=lambda r:r['audio_seconds_per_wall_second'])['policy'] if valid else None,
            'feature_manifest_sha256':sha(shared.ROOT/'features_batched/complete.json')}
    write_json(ROOT/'gpu_benchmark.json',report);commit()
    if not valid:raise RuntimeError('Small-model sustained GPU utilization below 60%; full training refused')
    return report


def fit(commit=lambda:None,seconds=9000):
    import sys
    sys.path.insert(0,'/app/SAPC-template/utils')
    import glm_asr_nano_dev_worker as official
    audit=json.loads((ROOT/'data/audit.json').read_text())
    if sha(ROOT/'data/train.jsonl')!=audit['train_sha256']:raise ValueError('Small-model audited manifest differs')
    rows=read_rows(ROOT/'data/train.jsonl')
    if shared.FEATURE_CACHE is None:shared.load_feature_cache()
    policy=json.loads((ROOT/'gpu_benchmark.json').read_text())['selected']
    # Cap effective update batches to preserve enough optimization steps; the
    # throughput benchmark tests actual policies before this identity is pinned.
    epochs=30
    plans=[shared.update_plan(rows,SEED+e,**policy) for e in range(epochs)]
    total=sum(map(len,plans));config=Config()
    identity={'audit_sha256':sha(ROOT/'data/audit.json'),'feature_manifest_sha256':sha(shared.ROOT/'features_batched/complete.json'),
              'worker_sha256':sha(__file__),'shared_worker_sha256':sha(shared.__file__),'model_sha256':sha(Path(__file__).with_name('indra_ctc.py')),
              'config':asdict(config),'policy':policy,'epochs':epochs,'peak_lr':.0015,'warmup':500,
              'seed':SEED,'teacher_weight':.2,'teacher_warmup_steps':500,'checkpoint_every':500}
    folder=ROOT/'training';folder.mkdir(exist_ok=True)
    marker=folder/'config.json'
    # JSON round-trip makes tuple/list identity comparison exact across recovery.
    identity=json.loads(json.dumps(identity))
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('Changed small-model training identity')
    write_json(marker,identity)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    # The shared frontend is constructed once; it is not part of the student.
    preprocessor=shared.load().preprocessor.eval().cuda();torch.set_num_threads(2)
    model=IndraCTC(config).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,betas=(.9,.98),weight_decay=.01,fused=True)
    step=epoch=cursor=0;best=float('inf');recovery=folder/'recovery.pt'
    if recovery.exists():
        saved=torch.load(recovery,map_location='cpu',weights_only=False)
        if saved['identity']!=identity:raise ValueError('Small-model recovery identity differs')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):state[k]=v.cuda()
        step,epoch,cursor,best=(saved[k] for k in ('step','epoch','cursor','best'))
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    write_json(folder/'gpu_dev_integration.json',quick_dev(model,official.manifest_rows(16),preprocessor));commit()
    dev=official.manifest_rows(500);started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def save():
        torch.save({'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                    'step':step,'epoch':epoch,'cursor':cursor,'best':best,'python_rng':random.getstate(),
                    'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},folder/'recovery.pt.next')
        (folder/'recovery.pt.next').replace(recovery)
        torch.save({'model':model.state_dict(),'config':asdict(config)},folder/'latest.pt.next')
        (folder/'latest.pt.next').replace(folder/'latest.pt');commit()
    with ThreadPoolExecutor(1) as pool,GPUUtilization() as utilization,(folder/'events.jsonl').open('a') as events:
        future=None
        while epoch<epochs:
            if cursor>=len(plans[epoch]):epoch+=1;cursor=0;continue
            batch=[rows[i] for i in plans[epoch][cursor][0]]
            if future is None:future=pool.submit(shared.load_wave_batch,batch)
            waited=time.monotonic();features,lengths=future.result();waited=time.monotonic()-waited
            ne,nc=epoch,cursor+1
            if nc>=len(plans[ne]):ne+=1;nc=0
            future=pool.submit(shared.load_wave_batch,[rows[i] for i in plans[ne][nc][0]]) if ne<epochs else None
            before=time.monotonic();optimizer.zero_grad(set_to_none=True)
            lr=learning_rate(step+1,total,peak=.0015,warmup=500)
            for group in optimizer.param_groups:group['lr']=lr
            loss,used=objective(model,batch,features,lengths,teacher_weight=.2 if step>=500 else 0.)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite tiny CTC loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();torch.cuda.synchronize();step+=1;cursor+=1
            event={'step':step,'epoch':epoch,'cursor':cursor,'loss':float(loss.detach()),'lr':lr,'grad_norm':float(norm),
                   'records':len(batch),'teacher_records':used if step>500 else 0,
                   'update_seconds':time.monotonic()-before,'data_wait_seconds':waited,
                   'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9}
            if step%25==0:event.update(utilization.summary())
            if step%1000==0 or step==total:
                event['dev']=quick_dev(model,dev,preprocessor)
                if event['dev']['wer']<best:
                    best=event['dev']['wer']
                    torch.save({'model':model.state_dict(),'config':asdict(config)},folder/'best.pt.next')
                    (folder/'best.pt.next').replace(folder/'best.pt')
                    write_json(folder/'best.json',{'step':step,'quick_dev':event['dev'],'weights_sha256':sha(folder/'best.pt')})
            events.write(json.dumps(event)+'\n');events.flush()
            exhausted=time.monotonic()-started>=seconds
            if step%100==0 or step==total or exhausted:
                write_json(folder/'progress.json',{**event,'max_updates':total,'training_complete':step==total,
                    'elapsed_seconds':time.monotonic()-started,'budget_exhausted':exhausted})
            if step%500==0 or step==total or exhausted:
                save()
            if exhausted:break
    if not (folder/'best.pt').exists():
        metrics=quick_dev(model,dev,preprocessor);best=metrics['wer']
        torch.save({'model':model.state_dict(),'config':asdict(config)},folder/'best.pt')
        write_json(folder/'best.json',{'step':step,'quick_dev':metrics,'weights_sha256':sha(folder/'best.pt')})
    shutil_copy(folder/'best.pt',folder/'selected.pt')
    write_json(folder/'export.json',{'selected_sha256':sha(folder/'selected.pt'),'step':step,'best_quick_wer':best,
               'seconds':time.monotonic()-started,'model':model.metadata()});commit()
    return json.loads((folder/'progress.json').read_text())


def shutil_copy(source,target):
    import shutil
    shutil.copy2(source,target)
