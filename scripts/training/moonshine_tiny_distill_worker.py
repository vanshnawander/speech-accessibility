"""Train-only sequence-distillation pilot against the fully supervised Tiny model."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import time

import moonshine_tiny_worker as tiny
from moonshine_tiny_utils import SEED,plan_epoch

SUPERVISED=Path('/runs/experiments/moonshine_tiny_20261016_v1')
PILOT=SUPERVISED/'distillation/student_pilot'


def train(commit,schedule_score):
    import numpy as np
    import torch
    comparison=json.loads((SUPERVISED/'comparison.json').read_text())
    epoch=comparison['selected_epochs']['best_wer']
    jobs=json.loads((SUPERVISED/'evaluation_jobs.json').read_text())
    tag='baseline_full' if epoch=='0' else f'epoch_{int(epoch):02d}_full'
    parent=Path(jobs[tag]['snapshot'])
    teacher=SUPERVISED/'distillation/teacher_pilot'
    report=json.loads((teacher/'report.json').read_text())
    if report['uses_dev_for_pseudo_labels'] or report['state']!='complete': raise RuntimeError('Require Train-only teacher targets')
    if tiny.digest(teacher/'predictions.jsonl')!=report['predictions_sha256']: raise RuntimeError('Teacher targets changed')
    predictions={r['id']:r for r in map(json.loads,(teacher/'predictions.jsonl').open())}
    audit=json.loads((SUPERVISED/'data/report.json').read_text()); source=SUPERVISED/'data/human.jsonl'
    if tiny.digest(source)!=audit['cache_sha256']: raise RuntimeError('Human labels changed')
    processor=tiny.processor_for(parent); rows=[]
    for line in source.open():
        human=json.loads(line)
        if human['id'] not in predictions: continue
        rows.append({**human,'loss_weight':.7,'corpus':'human'})
        prediction=predictions[human['id']]
        if prediction['accepted']:
            tokens=processor.tokenizer(prediction['pseudo_text'],add_special_tokens=False)['input_ids']+[2]
            rows.append({**human,'id':human['id']+'::teacher','text':prediction['pseudo_text'],
                         'tokens':tokens,'loss_weight':.3,'corpus':'teacher'})
    if sum(r['corpus']=='human' for r in rows)!=report['records']: raise RuntimeError('Teacher IDs are not all audited Train')
    policy=json.loads((SUPERVISED/'gpu_benchmark.json').read_text())['selected_policy']
    plans=[plan_epoch(rows,i,policy) for i in range(2)]
    config={'parent_snapshot':str(parent),'parent_weights_sha256':tiny.digest(parent/'model.safetensors'),
            'teacher_predictions_sha256':report['predictions_sha256'],'human_records':report['records'],
            'teacher_records':report['accepted'],'epochs':2,'policy':policy,'steps_per_epoch':list(map(len,plans)),
            'loss':'0.7 human CE + 0.3 teacher-sequence CE; weighted valid-token normalization',
            'worker_sha256':tiny.digest(__file__),'dev_used_for_pseudo_labels':False,'peak_learning_rate':5e-6}
    PILOT.mkdir(parents=True,exist_ok=True)
    if (PILOT/'config.json').exists() and json.loads((PILOT/'config.json').read_text())!=config:
        raise RuntimeError('Distillation pilot provenance changed')
    tiny.write_json(PILOT/'config.json',config); commit()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    latest=json.loads((PILOT/'latest.json').read_text()) if (PILOT/'latest.json').exists() else None
    model,processor=tiny.load_gpu_model(Path(latest['checkpoint']) if latest else parent)
    optimizer=tiny.optimizer_for(model); start_epoch=step=0
    if latest:
        saved=torch.load(Path(latest['checkpoint'])/'trainer.pt',map_location='cpu',weights_only=False)
        optimizer.load_state_dict(saved['optimizer']); start_epoch=saved['completed_epochs']; step=saved['step']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
    tiny.ROOT=PILOT
    evaluated=json.loads((PILOT/'evaluation_jobs.json').read_text()) if (PILOT/'evaluation_jobs.json').exists() else {}
    def evaluate(checkpoint,tag,limit):
        tiny.decode_dev(commit,model,processor,checkpoint,tag,limit)
        if tag not in evaluated:
            evaluated[tag]={'score_call_id':schedule_score(tag,limit),'limit':limit,'checkpoint':str(checkpoint)}
            tiny.write_json(PILOT/'evaluation_jobs.json',evaluated); commit()
    if not latest: evaluate(parent,'parent_dev1000',1000)
    if latest and f'epoch_{start_epoch:02d}_dev1000' not in evaluated:
        evaluate(Path(latest['checkpoint']),f'epoch_{start_epoch:02d}_dev1000',1000)
    total_steps=sum(map(len,plans)); warmup=max(1,min(10,total_steps//10)); model.train()
    with ThreadPoolExecutor(max_workers=12) as readers,tiny.Utilization() as utilization:
        for epoch_index in range(start_epoch,2):
            for update in plans[epoch_index]:
                optimizer.zero_grad(set_to_none=True); batches=[[rows[i] for i in indices] for indices in update]
                weights=[sum(len(r['tokens']) for r in batch)*batch[0]['loss_weight'] for batch in batches]
                step+=1
                lr=5e-6*step/warmup if step<=warmup else 5e-6*(.1+.9*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))/2)
                for group in optimizer.param_groups: group['lr']=lr
                value=0.; tick=time.monotonic()
                for batch,weight in zip(batches,weights):
                    loss=tiny.loss_for(model,tiny.collate_cpu(processor,batch,readers))
                    (loss*weight/sum(weights)).backward(); value+=float(loss.detach())*weight/sum(weights)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step(); torch.cuda.synchronize()
                event={'step':step,'epoch':epoch_index+1,'loss':value,'learning_rate':lr,'gradient_norm':float(norm),
                       'human_records':sum(r['corpus']=='human' for batch in batches for r in batch),
                       'teacher_records':sum(r['corpus']=='teacher' for batch in batches for r in batch),
                       'seconds':time.monotonic()-tick,'gpu':torch.cuda.get_device_name()}
                with (PILOT/'events.jsonl').open('a') as stream: stream.write(json.dumps(event)+'\n')
                if step%10==0: print(json.dumps(event),flush=True)
            checkpoint=PILOT/f'epoch_{epoch_index+1:02d}'; tiny.save_weights(model,processor,checkpoint)
            torch.save({'optimizer':optimizer.state_dict(),'completed_epochs':epoch_index+1,'step':step,
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},checkpoint/'trainer.pt')
            tiny.write_json(PILOT/'latest.json',{'checkpoint':str(checkpoint),'completed_epochs':epoch_index+1,'step':step})
            commit(); evaluate(checkpoint,f'epoch_{epoch_index+1:02d}_dev1000',1000)
    result={'state':'pilot_trained','steps':step,'completed_epochs':2,'evaluation_jobs':evaluated,
            'parent_weights_sha256':config['parent_weights_sha256'],'utilization':utilization.summary(),
            'gpu':torch.cuda.get_device_name(),'parameters':27092736}
    tiny.write_json(PILOT/'training_report.json',result); commit(); return result
