"""Extend the completed 1M schedule without resetting its learned training state.

The old branch is immutable. A new branch preserves weights, AdamW moments,
all RNG and the exact next batch; only audited scheduling/config headers change.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import torch

BASE=Path('/runs/experiments/compact_ctc_20261016_v1')
SOURCE=BASE/'indra_ctc_1m_fit_v2'
ROOT=BASE/'indra_ctc_1m_fit_v3'
TARGET_EPOCHS=90
HARD_SECONDS=28800


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def source_identity():
    return {name:sha(Path(__file__).with_name(name))
            for name in ('indra_ctc_long_resume.py','modal_indra_ctc_long.py')}


def extended_lr(step,config):
    schedule=config['scheduler'];position=max(0,step-schedule['start_step'])
    floor,peak=schedule['floor'],schedule['peak']
    if position<=schedule['warmup']:
        return floor+(peak-floor)*position/schedule['warmup']
    span=schedule['end_step']-schedule['start_step']-schedule['warmup']
    fraction=min(1.,(position-schedule['warmup'])/span)
    return floor+(peak-floor)*(1+math.cos(math.pi*fraction))/2


def translate_recovery(saved,config,config_sha):
    """Only scheduling/provenance headers differ; training state is untouched."""
    result=dict(saved)
    result['config_sha256']=config_sha
    result['batch_plan_sha256']=config['batch_plan']['batches_sha256']
    result['scheduler']={'identity':config['scheduler'],'last_step':saved['step'],
                         'next_lr':extended_lr(saved['step']+1,config)}
    return result


def prepare(commit=lambda:None):
    import indra_ctc_feature_kd as old
    from indra_fit_resume_handoff import _digest
    folder=ROOT/'training'
    if (folder/'config.json').exists():
        config=read(folder/'config.json')
        prepared=read(ROOT/'preflight.json')
        if prepared.get('passed') is not True or prepared['config_sha256']!=sha(folder/'config.json'):
            raise ValueError('Incomplete long preparation requires inspection before resuming')
        if config['long_resume_sources']!=source_identity():raise ValueError('Long continuation source changed')
        pointer=read(folder/'recovery_latest.json')
        if sha(folder/pointer['path'])!=pointer['sha256']:raise ValueError('Long recovery checksum differs')
        state=torch.load(folder/pointer['path'],map_location='cpu',weights_only=False)
        if state['config_sha256']!=sha(folder/'config.json'):raise ValueError('Long recovery recipe differs')
        return {'passed':True,'config_sha256':sha(folder/'config.json'),'step':state['step'],
                'target_epochs':TARGET_EPOCHS,'root':str(ROOT),'reused_preparation':True}
    started=time.monotonic()
    original=read(SOURCE/'training/config.json')
    provenance=old._baseline_provenance()
    if any(original.get(key)!=value for key,value in provenance.items()):
        raise ValueError('Original training source/data provenance changed')
    pointer=read(SOURCE/'training/recovery_latest.json')
    source_file=SOURCE/'training'/pointer['path']
    if sha(source_file)!=pointer['sha256']:raise ValueError('Original recovery checksum differs')
    saved=torch.load(source_file,map_location='cpu',weights_only=False)
    if (saved['config_sha256']!=sha(SOURCE/'training/config.json') or saved['step']!=pointer['step'] or
            saved['batch_plan_sha256']!=original['batch_plan']['batches_sha256'] or
            saved['scheduler']['identity']!=original['scheduler'] or saved['projection'] is not None):
        raise ValueError('Original recovery state/config/schedule differs')
    if (saved['epoch'],saved['batch_cursor'])!=old.plan_position(saved['cursor'],original['batch_plan']['epoch_batches']):
        raise ValueError('Original data cursor differs')
    selected=SOURCE/'training/selected.pt';outcome=read(SOURCE/'training/export.json')
    best=read(SOURCE/'training/best.json')
    if sha(selected)!=outcome['selected_sha256'] or best['weights_sha256']!=outcome['selected_sha256']:
        raise ValueError('Original best selection checksum differs')
    if saved['best']!=outcome['best_quick_wer']:
        raise ValueError('Original interrupted selection needs a separate reviewed repair')
    _,shared,_=old._dependencies()
    rows=shared.read_rows(SOURCE/'data/train.jsonl')
    plans,audit=old._batch_plan(rows,shared,original['policy'])
    if audit!=original['batch_plan']:raise ValueError('Original deterministic data plan changed')
    counts=list(audit['epoch_batches'])
    prefix_sha=audit['batches_sha256']
    for epoch in range(len(counts),TARGET_EPOCHS):
        batches=[batch[0] for batch in shared.update_plan(rows,old.SEED+epoch,**original['policy'])]
        plans.extend(batches);counts.append(len(batches))
    audit={**audit,'batches_sha256':hashlib.sha256(json.dumps(plans).encode()).hexdigest(),
           'planned_batches':len(plans),'epoch_batches':counts}
    if old.plan_position(saved['cursor'],counts)!=(saved['epoch'],saved['batch_cursor']):
        raise ValueError('Schedule extension changed the next data batch')
    folder.mkdir(parents=True,exist_ok=True);(ROOT/'data').mkdir(exist_ok=True)
    for name in ('train.jsonl','audit.json'):shutil.copy2(SOURCE/'data'/name,ROOT/'data'/name)
    plan_path=folder/'long_batch_plan.pt'
    torch.save({'plans':plans,'audit':audit},plan_path)
    config=copy.deepcopy(original)
    config.update({'version':3,'batch_plan':audit,'joint_max_steps':len(plans),'gpu_hard_seconds':HARD_SECONDS,
        'student_lr':1e-4,'long_resume_sources':source_identity(),'long_batch_plan_sha256':sha(plan_path),
        'scheduler':{'name':'continuous floor-to-peak warmup then cosine extension',
            'start_step':saved['step'],'end_step':len(plans),'warmup':200,'peak':1e-4,'floor':3e-5},
        'continuation':{'from_root':str(SOURCE),'from_config_sha256':sha(SOURCE/'training/config.json'),
            'from_recovery_sha256':pointer['sha256'],'from_step':saved['step'],
            'original_batch_prefix_sha256':prefix_sha,'target_total_branch_epochs':TARGET_EPOCHS,
            'preserved':'model, optimizer, Python/NumPy/Torch/CUDA RNG and exact next data batch'}})
    old.write_json(folder/'config.json',config);config_sha=sha(folder/'config.json')
    translated=translate_recovery(saved,config,config_sha)
    excluded={'config_sha256','batch_plan_sha256','scheduler'}
    before=_digest({key:value for key,value in saved.items() if key not in excluded})
    after=_digest({key:value for key,value in translated.items() if key not in excluded})
    if before!=after:raise ValueError('Schedule handoff altered training state')
    target=folder/source_file.name
    torch.save(translated,target)
    new_pointer={**pointer,'sha256':sha(target)}
    old.write_json(folder/'recovery_latest.json',new_pointer)
    shutil.copy2(selected,folder/'selected.pt');shutil.copy2(selected,folder/'baseline_reference.pt')
    shutil.copy2(SOURCE/'training/best.json',folder/'best.json')
    outcome.update({'config_sha256':config_sha,'training_complete':False,
                    'continued_from_root':str(SOURCE),'target_epochs':TARGET_EPOCHS})
    old.write_json(folder/'export.json',outcome)
    snapshot=ROOT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for path in (SOURCE/'source_snapshot').glob('*.py'):shutil.copy2(path,snapshot/path.name)
    for name in source_identity():shutil.copy2(Path(__file__).with_name(name),snapshot/name)
    # Verify a real backward pass using the recovered learned tensors, without
    # stepping or modifying the preserved optimizer or RNG checkpoint.
    student,teacher=old._load_models();student.load_state_dict(saved['student']['model'])
    torch.set_num_threads(2)
    batch=sorted(rows,key=lambda row:(float(row['duration']),row['id']))[20:22]
    waves=[shared.read_audio(row) for row in batch]
    with torch.no_grad():
        features,lengths=teacher.preprocessor(input_signal=torch.nn.utils.rnn.pad_sequence(waves,batch_first=True),
                                             length=torch.tensor([len(wave) for wave in waves]))
    logits,lengths=student(features.transpose(1,2),lengths,augment=False)
    loss=old._ctc_objective(shared,logits,lengths,batch);loss.backward()
    gradients=[p.grad for p in student.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.count_nonzero() for g in gradients):
        raise ValueError('Recovered-model CPU backward failed')
    report={'passed':True,'config_sha256':config_sha,'step':saved['step'],'root':str(ROOT),
        'target_epochs':TARGET_EPOCHS,'target_updates':len(plans),'preserved_state_sha256':before,
        'all_training_state_preserved':True,'original_recovery_sha256':pointer['sha256'],
        'actual_recovered_cpu_ctc_loss':float(loss.detach()),'finite_nonzero_gradients':True,
        'seconds':time.monotonic()-started}
    old.write_json(ROOT/'preflight.json',report);commit()
    print(json.dumps({'long_1m_preflight':report}),flush=True)
    return report


def fit(commit,allocation,deadline_unix,started):
    import indra_ctc_feature_kd as base
    config=read(ROOT/'training/config.json')
    if config['long_resume_sources']!=source_identity():raise ValueError('Continuation adapter source changed')
    plan_path=ROOT/'training/long_batch_plan.pt'
    if sha(plan_path)!=config['long_batch_plan_sha256']:raise ValueError('Extended data plan checksum differs')
    stored=torch.load(plan_path,map_location='cpu',weights_only=True)
    if stored['audit']!=config['batch_plan']:raise ValueError('Extended batch audit differs')
    def checked_plan(rows,shared,policy):
        order=hashlib.sha256(json.dumps([row['id'] for row in rows]).encode()).hexdigest()
        if order!=stored['audit']['record_order_sha256'] or policy!=config['policy']:
            raise ValueError('Extended plan belongs to different training data or batch policy')
        return stored['plans'],stored['audit']
    original_load=base.load_recovery
    def load_with_verified_best(folder,student,optimizer,config_sha,recipe,np):
        cursor,best,state=original_load(folder,student,optimizer,config_sha,recipe,np)
        outcome=read(folder/'export.json');selection=read(folder/'best.json')
        if sha(folder/'selected.pt')!=outcome['selected_sha256'] or selection['weights_sha256']!=outcome['selected_sha256']:
            raise ValueError('Retained best selection differs')
        if selection['quick_dev']['wer']!=outcome['best_quick_wer']:
            raise ValueError('Retained best metric differs')
        if best!=outcome['best_quick_wer']:
            print(json.dumps({'reconcile_independently_verified_best':True,'recovery_best':best,
                              'selected_best':outcome['best_quick_wer'],'recovery_step':cursor}),flush=True)
        return cursor,outcome['best_quick_wer'],state
    def select(folder,student,metrics,step,outcome,config_sha):
        path=folder/f'candidate_{step:07d}_{allocation}.pt'
        if path.exists():raise ValueError('Immutable allocation candidate already exists')
        pending=path.with_suffix('.pt.next');torch.save(base.deployment_checkpoint(student),pending);pending.replace(path)
        base.write_json(path.with_suffix('.json'),{'step':step,'quick_dev':metrics,'sha256':sha(path),'config_sha256':config_sha})
        if metrics['wer']<outcome['best_quick_wer']:
            pending=folder/'selected.pt.next';shutil.copy2(path,pending);pending.replace(folder/'selected.pt')
            outcome.update({'promoted':True,'selected_sha256':sha(folder/'selected.pt'),'step':step,
                            'best_quick_wer':metrics['wer'],'selected_metrics':metrics})
            base.write_json(folder/'best.json',{'step':step,'quick_dev':metrics,'weights_sha256':outcome['selected_sha256']})
            base.write_json(folder/'export.json',outcome)
    # This adapter is itself hashed in the new recipe and source snapshot.
    # Original workers/files and the v2 recovery never change.
    base.ROOT=ROOT;base.HARD_SECONDS=HARD_SECONDS;base.JOINT_STEPS=config['joint_max_steps']
    base._batch_plan=checked_plan;base.continuation_lr=extended_lr
    base.load_recovery=load_with_verified_best;base._select_candidate=select
    return base.fit(commit,started=started,allocation=allocation,deadline_unix=deadline_unix)
