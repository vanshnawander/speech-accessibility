"""One-hour maximum continuation pilot; exact stopping deadline also enforced independently."""
import json,time,random,gc,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import asr_balanced_worker as w
from asr_balanced_rl import bucket,safe_groups,fast_update
ROOT=Path('/runs/experiments/cohere_budget_20261021')


def run(commit,schedule_score):
    root=ROOT/'cohere';root.mkdir(parents=True,exist_ok=True);w.ROOT=ROOT
    source=json.loads((ROOT/'source.json').read_text());control=json.loads((ROOT/'budget_control.json').read_text())
    latest_path=root/'latest.json';latest=json.loads(latest_path.read_text()) if latest_path.exists() else None
    checkpoint=Path(latest['checkpoint'] if latest else source['checkpoint'])
    if w.digest(checkpoint/'model.safetensors')!=(latest or source)['weights_sha256']:raise RuntimeError('Budget model integrity failed')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.set_num_threads(4)
    random.seed(w.SEED);np.random.seed(w.SEED);torch.manual_seed(w.SEED);torch.cuda.manual_seed_all(w.SEED)
    _,rows=w.data('cohere')
    queues=[[] for _ in range(8)]
    for i,row in enumerate(rows):queues[bucket(row['duration'])].append(i)
    for b,indices in enumerate(queues):random.Random(w.SEED+b).shuffle(indices)
    positions=[0]*8;updates=0;baselines={};seen=set();jobs={};start=time.time()
    model,processor=w.load('cohere',checkpoint)
    opt=w.make_optimizer(model,None,2e-7)
    state=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
    if state['parameter_names']!=[n for n,_ in model.named_parameters()]:raise RuntimeError('Budget optimizer ordering differs')
    opt.load_state_dict(state['optimizer'])
    for group in opt.param_groups:group['lr']=2e-7
    if latest:
        saved=state['budget_state'];positions=saved['positions'];updates=saved['updates'];baselines=saved['baselines'];seen=set(saved['seen_ids']);jobs=saved['jobs'];start=saved['start_unix']
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);del state
    def evaluate(path,tag):
        if tag in jobs:return
        w.decode('cohere',str(path),tag,1,1000,commit,model=model)
        jobs[tag]={'score_call_id':schedule_score(tag),'checkpoint':str(path),'records':1000}
        w.write(root/'evaluation_jobs.json',jobs);commit()
    # Same decoder, IDs, beam width and precision as the existing Dev1000 experiment.
    if not latest:evaluate(source['checkpoint'],'budget_start_dev1000')
    reference,_=w.load('cohere',Path(source['checkpoint']),False,reference='bf16')
    deadline=min(start+3600,control['hard_stop_unix']-25*60)
    config={'state':'budget_limited_partial_training','source':source,'learning_rate':2e-7,'maximum_rl_seconds':3600,'maximum_updates':96,
        'train_deadline_unix':deadline,'hard_app_stop_unix':control['hard_stop_unix'],'records_per_logical_update':64,'bucket_records_per_update':8,
        'reference':'Frozen starting checkpoint, BF16 inference weights','actor_and_optimizer':'FP32; same SOAP state continued',
        'scope':'Not a full epoch. All Train IDs remain eligible; record exact IDs actually used. No Dev labels enter training.',
        'optimizer_recipe':'same validated critic-free clipped sequence RL, short RLOO k2, historical duration baseline, .1 teacher-forced CE anchor',
        'source_hashes':{n:w.digest(Path('/app')/n) for n in ('asr_balanced_worker.py','asr_balanced_rl.py','asr_soap.py','cohere_budget_worker.py')}}
    w.write(root/'config.json',config);commit()
    def save():
        path=root/'recovery'/f'rl_update_{updates:04d}'
        w.weights(model,processor,path)
        budget_state={'positions':positions,'updates':updates,'baselines':baselines,'seen_ids':sorted(seen),'jobs':jobs,'start_unix':start}
        torch.save({'optimizer':w.cpu_optimizer_state(opt),'critic':None,'parameter_names':[n for n,_ in model.named_parameters()],
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
            'jobs':jobs,'pending':None,'budget_state':budget_state},path/'trainer.pt')
        record={'state':'budget_pilot','checkpoint':str(path),'updates':updates,'unique_train_ids_seen':len(seen),
            'weights_sha256':w.digest(path/'model.safetensors'),'trainer_sha256':w.digest(path/'trainer.pt')}
        w.write(latest_path,record);commit()
        for old in sorted(path.parent.iterdir(),key=lambda p:p.stat().st_mtime)[:-2]:
            if old!=path:shutil.rmtree(old)
        commit();return record
    with ThreadPoolExecutor(32) as readers,w.helper('cohere').Utilization() as utilization:
        while updates<96 and time.time()<deadline:
            selected=[]
            for b,queue in enumerate(queues):
                for _ in range(8):selected.append(rows[queue[positions[b]%len(queue)]]);positions[b]+=1
            groups=[list(range(b*8,(b+1)*8)) for b in range(8)]
            groups=safe_groups(selected,groups,max_items=8,padded_seconds=192,padded_tokens=2048)
            opt.zero_grad(set_to_none=True);metrics=[];tick=time.monotonic()
            for indices in groups:
                sample=[selected[i] for i in indices];batch=w.gpu(w.prepare('cohere',processor,sample,readers))
                metrics.append(fast_update(model,reference,opt,processor,'cohere',batch,sample,baselines,w.ce,w.freeze_bn,accumulate=True,loss_scale=len(sample)/64));del batch
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);updates+=1
            seen.update(row['record_id'] for row in selected)
            w.event(root,{'event':'budget_rl_update','updates':updates,'records':64,'unique_train_ids_seen':len(seen),'bucket_records':[8]*8,
                'loss':sum(m['loss']*len(g) for m,g in zip(metrics,groups))/64,'reward':sum(m['reward']*len(g) for m,g in zip(metrics,groups))/64,
                'gradient_norm':float(norm),'seconds':time.monotonic()-tick,'seconds_remaining':max(0,deadline-time.time()),
                'utilization':utilization.report(),'capped_outputs':sum(m['capped_outputs'] for m in metrics)})
            if updates%15==0:save()
    final=save();del reference;gc.collect();torch.cuda.empty_cache()
    evaluate(final['checkpoint'],'budget_final_dev1000')
    result={'state':'pilot_fitting_and_decoding_complete','updates':updates,'unique_train_ids_seen':len(seen),'final':final,'source':source,'evaluation_jobs':jobs,
        'note':'Budget-limited partial RL; choose checkpoints only after matched official Dev1000 scores.'}
    w.write(root/'result.json',result);commit();return result
