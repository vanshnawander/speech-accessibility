"""Isolated TRAIN-only ablation of the current 5M checkpoint's ability to fit."""
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import time

BASE=Path('/runs/experiments/compact_ctc_20261016_v1')
SOURCE=BASE/'pretrained_ctc_5m_v1'
ROOT=BASE/'pretrained_ctc_5m_v2'
ARMS=('original_joint','clean_joint','clean_human')
SEED=2026101802
MAX_UPDATES=1000


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.next')
    pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def fitting_policy(model,arm):
    import torch
    if arm not in ARMS:raise ValueError('Unknown fitting arm')
    original={'augmentation':model.spec_augmentation is not None,
              'dropout_modules':sum(isinstance(m,torch.nn.modules.dropout._DropoutNd) for m in model.modules())}
    if arm!='original_joint':
        model.spec_augmentation=None
        for module in model.modules():
            if isinstance(module,torch.nn.modules.dropout._DropoutNd):module.p=0.
            # NeMo SDPA uses its float dropout_rate, not the Dropout child.
            if hasattr(module,'dropout_rate') and isinstance(module.dropout_rate,(int,float)):
                module.dropout_rate=0.
    return {'arm':arm,'original':original,'augmentation':model.spec_augmentation is not None,
            'active_dropout_modules':sum(isinstance(m,torch.nn.modules.dropout._DropoutNd) and m.p>0
                                         for m in model.modules()),'human_weight':1.,
            'cohere_weight':0. if arm=='clean_human' else .2,
            'native_kl_weight':0. if arm=='clean_human' else .1}


def choose_rows(rows):
    selected=[];control=[]
    for lo,hi in ((1.5,3.),(3.,4.5),(4.5,6.),(6.,8.)):
        bucket=[r for r in rows if lo<=float(r['duration'])<hi and len(r['text'].split())>=2]
        bucket.sort(key=lambda r:hashlib.sha256(('fit-ablation:'+r['id']).encode()).digest())
        if len(bucket)<40:raise ValueError('Insufficient training examples for balanced duration buckets')
        selected.extend(bucket[:32]);control.extend(bucket[32:40])
    assert len({r['id'] for r in selected+control})==160
    return selected,control


def prepare(commit=lambda:None):
    import torch
    import pretrained_ctc_5m_worker as native
    from nemo.collections.asr.models import EncDecCTCModelBPE
    if torch.cuda.is_available():raise RuntimeError('Diagnostic preparation must run on CPU')
    if ROOT.exists():raise RuntimeError('Diagnostic destination already exists; preserve existing results')
    shared,_=native.dependencies()
    state=native.validate_resume(SOURCE/'training',sha(SOURCE/'training/config.json'))
    train,control=choose_rows(native._rows(shared))
    ordered=sorted(native._rows(shared),key=lambda r:(r['duration'],r['id']))
    indices={row['id']:i for i,row in enumerate(ordered)}
    manifest=read(shared.ROOT/'features_batched/complete.json')
    wanted={r['id'] for r in train+control};features={}
    for index in sorted({indices[uid]//1024 for uid in wanted}):
        info=manifest['shards'][index];path=shared.ROOT/'features_batched'/info['path']
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=info['sha256']:raise ValueError('Feature checksum differs')
        values=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        features.update({uid:value for uid,value in values.items() if uid in wanted})
    if set(features)!=wanted:raise ValueError('Incomplete diagnostic feature subset')
    model=EncDecCTCModelBPE.restore_from(str(SOURCE/'training/initial.nemo'),map_location=torch.device('cpu'))
    model.load_state_dict(state['model'],strict=True);model.encoder.set_default_att_context_size([70,0])
    torch.set_num_threads(2);model.eval().requires_grad_(True)
    probe=sorted(train,key=lambda r:r['duration'])[:2]
    lengths=torch.tensor([features[r['id']].shape[1] for r in probe])
    values=torch.nn.utils.rnn.pad_sequence([features[r['id']].T.float() for r in probe],batch_first=True).transpose(1,2)
    output,valid=native._native_logits(model,values,lengths)
    loss=shared.loss_ctc(output,valid,[r['tokens'] for r in probe],model.decoder.num_classes_with_blank-1)
    loss.backward();gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in gradients) or not any(g.count_nonzero() for g in gradients):
        raise ValueError('Actual checkpoint/subset backward failed')
    folder=ROOT/'training';folder.mkdir(parents=True)
    pointer=read(SOURCE/'training/latest.json')
    # Use the already validated state, not a newer pointer read during copying.
    recovery=folder/'source_recovery.pt';torch.save(state,recovery)
    batch=ROOT/'data/probe.pt';batch.parent.mkdir()
    torch.save({'train':train,'control':control,'features':features},batch)
    config={'scope':'TRAIN128 memorization plus 32 unseen TRAIN controls; no Dev/Test training or generalization claim',
            'source_step':state['step'],'source_epoch':state['epoch'],
            'source_config_sha256':state['config_sha256'],'source_recovery_sha256':sha(recovery),
            'probe_sha256':sha(batch),'source_initial_sha256':sha(SOURCE/'training/initial.nemo'),
            'arms':list(ARMS),'updates_per_arm':MAX_UPDATES,'lr':1e-4,'seed':SEED,
            'train_records':128,'control_records':32,'parameters':native.model_parameters(model),
            'source_spec_augment':dict(model.cfg.spec_augment),
            'source_encoder_dropout':{k:v for k,v in model.cfg.encoder.items() if 'drop' in k},
            'worker_sha256':sha(__file__),'preflight_loss':float(loss.detach()),'passed':True}
    write(folder/'config.json',config)
    snapshot=ROOT/'source_snapshot';snapshot.mkdir();shutil.copy2(__file__,snapshot/Path(__file__).name)
    commit();print(json.dumps({'fitting_diagnostic_prepared':config}),flush=True)
    return config


def run(commit=lambda:None,deadline_unix=None):
    import numpy as np
    import torch
    import pretrained_ctc_5m_worker as native
    from nemo.collections.asr.models import EncDecCTCModelBPE
    started=time.monotonic();folder=ROOT/'training';config=read(folder/'config.json')
    if not config['passed'] or sha(__file__)!=config['worker_sha256']:raise ValueError('Diagnostic preflight/source differs')
    if sha(folder/'source_recovery.pt')!=config['source_recovery_sha256'] or sha(ROOT/'data/probe.pt')!=config['probe_sha256']:
        raise ValueError('Diagnostic checkpoint/subset differs')
    if sha(SOURCE/'training/initial.nemo')!=config['source_initial_sha256']:raise ValueError('Source architecture differs')
    saved=torch.load(folder/'source_recovery.pt',map_location='cpu',weights_only=False)
    data=torch.load(ROOT/'data/probe.pt',map_location='cpu',weights_only=False)
    shared,_=native.dependencies();shared.FEATURE_CACHE=data['features'];torch.set_num_threads(2)
    train,control=data['train'],data['control'];blank=None
    lengths=torch.tensor([data['features'][r['id']].shape[1] for r in train],device='cuda')
    values=torch.nn.utils.rnn.pad_sequence([data['features'][r['id']].T.float() for r in train],batch_first=True).transpose(1,2).cuda()
    teacher=native._load_teacher().cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):targets,target_lengths=native._teacher_logits(teacher,values,lengths)
    del teacher;torch.cuda.empty_cache();results=[]
    # Every arm gets identical learned weights, AdamW moments and RNG. Only the
    # explicitly named objective/regularization changes; the live run is untouched.
    with shared.GPUUtilization() as utilization:
        for arm in ARMS:
            if time.time()>deadline_unix-90:break
            model=EncDecCTCModelBPE.restore_from(str(SOURCE/'training/initial.nemo'),map_location=torch.device('cpu')).cuda()
            model.preprocessor.featurizer.dither=0.;model.preprocessor.featurizer.pad_to=0
            model.encoder.set_default_att_context_size([70,0]);model.requires_grad_(True)
            optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],betas=(.9,.98),weight_decay=.01,fused=True)
            native.load_resume_state(model,optimizer,copy.deepcopy(saved),'cuda')
            policy=fitting_policy(model,arm);blank=model.decoder.num_classes_with_blank-1
            random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
            for group in optimizer.param_groups:group['lr']=config['lr']
            initial=native.quick_metrics(model,train,shared,train=True)
            history=[];model.train();arm_start=time.monotonic();metrics=initial
            for step in range(1,MAX_UPDATES+1):
                if time.time()>deadline_unix-45:break
                before=time.monotonic();optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits,valid=native._native_logits(model,values,lengths)
                if not torch.equal(valid,target_lengths):raise ValueError('Teacher/student frame grid differs')
                gold=shared.loss_ctc(logits,valid,[r['tokens'] for r in train],blank)
                supervised=gold if arm=='clean_human' else native._ctc(shared,logits,valid,train,blank)
                kd=native.soft_targets_loss(logits,targets,valid,blank) if arm!='clean_human' else logits.new_tensor(0.)
                loss=supervised+policy['native_kl_weight']*kd
                if not torch.isfinite(loss):raise FloatingPointError('Diagnostic loss is nonfinite')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step();torch.cuda.synchronize()
                event={'arm':arm,'step':step,'loss':float(loss.detach()),'human_ctc':float(gold.detach()),
                       'kd':float(kd.detach()),'grad_norm':float(norm),'update_seconds':time.monotonic()-before,
                       'elapsed_seconds':time.monotonic()-started,**utilization.summary()}
                if step%100==0 or step==MAX_UPDATES:
                    metrics=native.quick_metrics(model,train,shared,train=True);event['train128']=metrics
                    event['control32']=native.quick_metrics(model,control,shared,train=True)
                    history.append(event);write(folder/(arm+'_progress.json'),event)
                if step%25==0:print(json.dumps({'fitting_diagnostic':event}),flush=True)
                if step>=100 and metrics['wer']<.05 and metrics['cer']<.05:break
            recovery={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,
                      'source_step':config['source_step'],'arm':arm,'policy':policy,'config_sha256':sha(folder/'config.json'),
                      'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                      'cuda_rng':torch.cuda.get_rng_state_all(),'resumable':True}
            path=folder/(arm+'_recovery.pt');torch.save(recovery,path)
            result={'arm':arm,'policy':policy,'initial_train128':initial,'final_train128':native.quick_metrics(model,train,shared,train=True),
                    'control32':native.quick_metrics(model,control,shared,train=True),'history':history,
                    'updates':step,'seconds':time.monotonic()-arm_start,'checkpoint':path.name,'sha256':sha(path)}
            results.append(result);write(folder/(arm+'_result.json'),result);commit()
            print(json.dumps({'fitting_arm_complete':result}),flush=True)
            del model,optimizer,recovery;torch.cuda.empty_cache()
    report={'arms':results,'source_step':config['source_step'],'live_training_modified':False,
            'scope':config['scope'],'seconds':time.monotonic()-started,'complete':len(results)==3}
    write(ROOT/'report.json',report);commit();return report
