"""Modal full-weight SOAP + PPO; immutable parents, whole-Train coverage and SCTK Dev."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from datetime import datetime,timezone
import copy
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
import numpy as np
import torch
from asr_soap import BlockSOAP
from asr_ppo import ValueTap,response_mask,gae,objective
from asr_balanced_rl import balanced_rows,safe_groups,vocabulary_ce,fast_update

ROOT=Path('/runs/experiments/asr_balanced_fast_rl_20261021_v2')
PARENTS={'cohere':Path('/runs/experiments/cohere_lora_20261014_v1'),
         'tiny':Path('/runs/experiments/moonshine_tiny_20261016_v1')}
SEED=20261021


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.next');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def event(folder,value):
    value={**value,'utc':datetime.now(timezone.utc).isoformat()}
    with (folder/'events.jsonl').open('a') as stream:stream.write(json.dumps(value,allow_nan=False)+'\n');stream.flush()
    write(folder/'progress.json',value);print(json.dumps(value,allow_nan=False),flush=True)


def helper(family):
    if family=='cohere':import cohere_lora_worker as worker
    else:import moonshine_tiny_worker as worker
    return worker


def data(family):
    worker=helper(family)
    report,rows=worker.read_data() if family=='cohere' else worker.training_rows()
    ids=[r['record_id'] if family=='cohere' else r['id'] for r in rows]
    if len(rows)!=336075 or len(set(ids))!=336075:raise RuntimeError('Require all 336,075 unique Train recordings')
    with Path('/source/SAPC2-train-dev/manifest/Train.csv').open() as stream:original={r['id']:r for r in csv.DictReader(stream)}
    if set(ids)!=set(original):raise RuntimeError('Train cache differs from official Train IDs')
    with Path('/source/SAPC2-train-dev/manifest/Dev.csv').open() as stream:dev_speakers={r['speaker'] for r in csv.DictReader(stream)}
    if dev_speakers & {r['speaker'] for r in rows}:raise RuntimeError('Train/Dev leakage')
    for row,uid in zip(rows,ids):
        row['refs']=[original[uid]['norm_text_with_disfluency'],original[uid]['norm_text_without_disfluency']]
    return report,rows


def load(family,checkpoint=None,training=True,reference=False):
    worker=helper(family)
    if family=='cohere':
        from transformers import CohereAsrForConditionalGeneration,AutoProcessor
        if checkpoint:
            model=CohereAsrForConditionalGeneration.from_pretrained(str(checkpoint),local_files_only=True,dtype=torch.bfloat16 if reference=='bf16' else (torch.float32 if training or reference else torch.bfloat16),attn_implementation='sdpa').cuda()
        else:
            from peft import PeftModel
            base=CohereAsrForConditionalGeneration.from_pretrained(str(worker.MODEL),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').float()
            adapter=PARENTS[family]/'snapshots/step_011044/adapter'
            if digest(adapter/'adapter_model.safetensors')!='6ea5beed98ea95d0a2f57536c35ab97c5cb716305cbdd1f560eb4832837357d3':raise RuntimeError('Epoch-3 LoRA identity mismatch')
            model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).merge_and_unload().cuda()
        processor=AutoProcessor.from_pretrained(str(checkpoint or worker.MODEL),local_files_only=True)
        if training:processor.feature_extractor.max_audio_clip_s=185.
    else:
        from transformers import MoonshineForConditionalGeneration
        checkpoint=Path(checkpoint or PARENTS[family]/'snapshots/step_006535')
        if checkpoint==PARENTS[family]/'snapshots/step_006535' and digest(checkpoint/'model.safetensors')!='352b7e4380b2447126aecf2dba05c68ca04461b1c553f8fe0c823363d9f5db12':raise RuntimeError('Tiny epoch-5 identity mismatch')
        model=MoonshineForConditionalGeneration.from_pretrained(str(checkpoint),local_files_only=True,torch_dtype=torch.bfloat16 if reference=='bf16' else (torch.float32 if training or reference else torch.bfloat16),attn_implementation='sdpa').cuda()
        processor=worker.processor_for(checkpoint)
    for p in model.parameters():p.requires_grad_(training)
    if training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.config.use_cache=False
        # Identical old/new policy probabilities require no stochastic dropout.
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
            if hasattr(module,'attention_dropout'):module.attention_dropout=0.
        model.train()
        freeze_bn(model)
    else:model.eval()
    return model,processor


def freeze_bn(model):
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()


def prepare(family,processor,rows,readers):
    return helper(family).collate_cpu(processor,rows,readers)


def gpu(batch):
    return {k:v.to('cuda',non_blocking=True) for k,v in batch.items()}


def ce(model,batch):
    labels=batch['labels'];inputs={k:v for k,v in batch.items() if k!='labels'}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=model(**inputs,use_cache=False).logits
        if logits.shape[:2]!=labels.shape:raise RuntimeError('Teacher-forced target alignment changed')
        return vocabulary_ce(logits,labels)


def weights(model,processor,path):
    path=Path(path)
    if path.exists():return path
    temp=path.with_name(path.name+'.next')
    if temp.exists():shutil.rmtree(temp)
    temp.mkdir(parents=True)
    config=model.config.use_cache;model.config.use_cache=True
    try:
        model.save_pretrained(temp,safe_serialization=True,max_shard_size='10GB')
        processor.save_pretrained(temp)
        # Training processes whole files. Export normal native inference chunk size.
        if hasattr(processor,'feature_extractor') and hasattr(processor.feature_extractor,'max_audio_clip_s'):
            saved=processor.feature_extractor.max_audio_clip_s;processor.feature_extractor.max_audio_clip_s=35.
            processor.save_pretrained(temp);processor.feature_extractor.max_audio_clip_s=saved
    finally:model.config.use_cache=config
    temp.rename(path);return path


def policy(family,phase,scale=1.):
    if family=='cohere':
        return dict(max_items=max(1,int((16 if phase=='sft' else 8)*scale)),padded_seconds=max(192,int((256 if phase=='sft' else 192)*scale)),attention_cost=40000,
                    padded_decoder_tokens=int(4096*max(1.,scale)),accumulation=4)
    return dict(max_items=max(1,int((128 if phase=='sft' else 32)*scale)),padded_seconds=max(192,int((768 if phase=='sft' else 384)*scale)),attention_cost=60000,
                decoder_tokens=int(16384*max(1.,scale)),accumulation=2)


def plan(family,rows,epoch,limits):return helper(family).plan_epoch(rows,epoch+7,limits)


def make_optimizer(model,tap,lr):
    params=list(model.parameters())+(list(tap.head.parameters()) if tap else [])
    return BlockSOAP(params,lr=lr,betas=(.9,.95),weight_decay=.01,block_size=64,precondition_frequency=20)


def aligned(model,tap,acoustic,sequences,prefix,mask):
    decoder=sequences[:,:-1]
    decoder_mask=torch.cat((torch.ones((len(decoder),prefix),dtype=torch.bool,device=decoder.device),mask),dim=1)[:,:-1]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(**acoustic,decoder_input_ids=decoder,decoder_attention_mask=decoder_mask,use_cache=False)
        logits=output.logits[:,prefix-1:prefix-1+mask.shape[1]].float()
        actions=sequences[:,prefix:]
        logp=logits.gather(-1,actions.unsqueeze(-1)).squeeze(-1)-torch.logsumexp(logits,dim=-1)
        values=tap.values(prefix-1,mask.shape[1]) if tap else None
    return logp,values


def rewards_for(rows,texts,capped):
    from normalize_hyp import normalize_text
    from quick_dev_eval import score_pair
    rewards=[];wers=[];cers=[]
    for row,text,cap in zip(rows,texts,capped):
        hyp=normalize_text(text)
        we,wn=score_pair(hyp,row['refs']);ce_,cn=score_pair(hyp,row['refs'],chars=True)
        wer=we/max(1,wn);cer=ce_/max(1,cn)
        rewards.append(1-.7*wer-.3*cer-(.25 if cap else 0.));wers.append(wer);cers.append(cer)
    return torch.tensor(rewards,device='cuda'),{'train_sample_wer':float(np.mean(wers)),'train_sample_cer':float(np.mean(cers)),
                 'reward':float(np.mean(rewards)),'capped_outputs':sum(capped)}


def collect(model,reference,tap,processor,family,batch,rows):
    acoustic={k:v for k,v in batch.items() if k not in ('labels','decoder_input_ids','decoder_attention_mask')}
    if family=='cohere':prompt=processor.get_decoder_prompt_ids(language='en',punctuation=True)
    else:prompt=[model.config.decoder_start_token_id or model.config.bos_token_id]
    prompt=torch.tensor(prompt,device='cuda',dtype=torch.long).unsqueeze(0).expand(len(rows),-1)
    prefix=prompt.shape[1]
    context=getattr(model.config,'max_position_embeddings',1024) if family=='cohere' else 2048
    cap=min(context-prefix,max(48,int(max(float(r['duration']) for r in rows)*12)+32,max(len(r['tokens']) for r in rows)+32))
    config=copy.deepcopy(model.generation_config)
    for key,value in {'do_sample':True,'num_beams':1,'temperature':1.,'top_k':0,'top_p':1.,'typical_p':1.,
         'repetition_penalty':1.,'no_repeat_ngram_size':0,'min_length':0,'min_new_tokens':0,
         'forced_bos_token_id':None,'forced_eos_token_id':None,'suppress_tokens':None,'begin_suppress_tokens':None,
         'forced_decoder_ids':None}.items():setattr(config,key,value)
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        generated=model.generate(**acoustic,decoder_input_ids=prompt,generation_config=config,max_new_tokens=cap,
                               use_cache=True,return_dict_in_generate=True,output_scores=True)
        sequences=generated.sequences.detach();actions=sequences[:,prefix:]
        mask=response_mask(actions,model.config.eos_token_id)
        # Capture actual sampling-policy probabilities; assert the scoring pass matches.
        sampled=torch.stack([torch.log_softmax(score.float(),-1).gather(1,actions[:,i:i+1]).squeeze(1)
                             for i,score in enumerate(generated.scores)],1)
        del generated
        old_logp,old_values=aligned(model,tap,acoustic,sequences,prefix,mask)
        difference=(old_logp-sampled)[mask].abs().max().item()
        if difference>.15:raise RuntimeError(f'Sampled and rescored policy log probabilities differ: {difference}')
        if family=='cohere':reference.cuda()
        ref_logp,_=aligned(reference,None,acoustic,sequences,prefix,mask)
        if family=='cohere':reference.cpu()
        old_logp=sampled
    capped=[not bool((row==model.config.eos_token_id).any()) for row in actions]
    texts=processor.batch_decode(actions,skip_special_tokens=True)
    task,stats=rewards_for(rows,texts,capped)
    token_rewards=-.02*(old_logp-ref_logp).masked_fill(~mask,0)
    lengths=mask.sum(-1)
    token_rewards[torch.arange(len(rows),device='cuda'),lengths-1]+=task
    advantages,returns=gae(token_rewards,old_values,mask)
    tap.hidden=None
    model.train();freeze_bn(model)
    return dict(acoustic=acoustic,sequences=sequences,prefix=prefix,mask=mask,old_logp=old_logp.detach(),
        old_values=old_values.detach(),advantages=advantages.detach(),returns=returns.detach(),batch=batch),{
            **stats,'sampling_logprob_max_difference':difference,'response_tokens':int(mask.sum()),
            'reference_sample_kl':float((old_logp-ref_logp)[mask].mean())}


def ppo_update(model,reference,tap,opt,processor,family,batch,rows,passes=2,anchor=.1):
    rollout,stats=collect(model,reference,tap,processor,family,batch,rows)
    metrics=[]
    for reuse in range(passes):
        opt.zero_grad(set_to_none=True)
        logp,values=aligned(model,tap,rollout['acoustic'],rollout['sequences'],rollout['prefix'],rollout['mask'])
        loss,metric=objective(logp,values,rollout['old_logp'],rollout['old_values'],rollout['advantages'],rollout['returns'],rollout['mask'])
        # Do not optimize an already stale batch after observing excessive divergence.
        if float(metric['approx_kl'])>.02:
            metrics.append({'kl_early_stop':True,**{k:float(v) for k,v in metric.items()}});break
        tap.hidden=None
        loss.backward()
        # Separate graphs keep the memory bounded; same input/Train targets anchor PPO.
        anchored=ce(model,batch)
        if anchor:(anchor*anchored).backward()
        tap.hidden=None
        norm=torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(tap.head.parameters()),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite PPO objective')
        opt.step()
        metrics.append({'reuse':reuse+1,'loss':float(loss.detach()),'teacher_forced_ce':float(anchored.detach()),
                        'anchor_coefficient':anchor,'gradient_norm':float(norm),**{k:float(v) for k,v in metric.items()}})
    if not any('reuse' in m for m in metrics):raise RuntimeError('No PPO optimizer update was applied')
    opt.zero_grad(set_to_none=True)
    return {**stats,'ppo_updates':metrics,'loss':metrics[0].get('loss',0.)}


def cpu_optimizer_state(opt):
    def convert(x):
        if torch.is_tensor(x):return x.detach().cpu()
        if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
        if isinstance(x,list):return [convert(v) for v in x]
        if isinstance(x,tuple):return tuple(convert(v) for v in x)
        return x
    return convert(opt.state_dict())


def smoke(family,commit):
    base_folder=ROOT/family;folder=base_folder/'preflight_attempts'/str(time.time_ns());folder.mkdir(parents=True,exist_ok=True)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(8)
    _,rows=data(family)
    selected=sorted([r for r in rows if 2<float(r['duration'])<5],key=lambda r:r['id'])[:4]
    model,processor=load(family);tap=ValueTap(model);opt=make_optimizer(model,tap,5e-6)
    before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if 'encoder' in n and n.endswith('weight') and p.ndim==2}
    first=next(iter(before));before={first:before[first]}
    losses=[]
    with ThreadPoolExecutor(128) as readers:
        batch=gpu(prepare(family,processor,selected,readers))
        for _ in range(2):
            opt.zero_grad(set_to_none=True);loss=ce(model,batch);loss.backward();tap.hidden=None
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True)
        # Save the complete real optimizer and RNG, then replay a stochastic update.
        replay_path=folder/'smoke_recovery';weights(model,processor,replay_path)
        saved={'optimizer':cpu_optimizer_state(opt),'critic':copy.deepcopy(tap.head.state_dict()),
               'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
        torch.save(saved,folder/'smoke_trainer.pt');del saved
        def advance():
            opt.zero_grad(set_to_none=True);loss=ce(model,batch);loss.backward();tap.hidden=None
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);return float(loss.detach())
        expected=advance();expected_weight=dict(model.named_parameters())[first].detach().cpu().clone()
        state=torch.load(folder/'smoke_trainer.pt',map_location='cpu',weights_only=False)
        # Cohere save_pretrained converts parameter names back to NeMo layout.
        # from_pretrained must apply the inverse mapping; raw load_state_dict is wrong.
        restored_model=type(model).from_pretrained(str(replay_path),local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
        loaded=model.load_state_dict(restored_model.state_dict(),strict=True)
        del restored_model;gc.collect()
        # Tied weights omitted by safetensors are restored by their shared storage.
        opt.load_state_dict(state['optimizer']);tap.head.load_state_dict(state['critic'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);del state
        actual=advance();difference=float((expected_weight-dict(model.named_parameters())[first].detach().cpu()).abs().max())
        diagnostic={'expected_loss':expected,'actual_loss':actual,'weight_difference':difference,'missing_key_count':len(loaded.missing_keys),'unexpected_key_count':len(loaded.unexpected_keys)}
        write(base_folder/'recovery_diagnostic.json',diagnostic);commit();print(json.dumps({'event':'recovery_diagnostic','family':family,**diagnostic}),flush=True)
        if abs(actual-expected)>1e-5 or difference>1e-6:raise RuntimeError('SOAP optimizer recovery diverged: '+str(diagnostic))
        # Teacher forcing should learn these same four examples under controlled dropout.
        if losses[-1]>losses[0]*1.1:raise RuntimeError('Teacher-forced loss increased excessively')
        changed=float((before[first]-dict(model.named_parameters())[first].detach().cpu()).abs().max())
        if changed==0:raise RuntimeError('Encoder weights did not train')
        del opt;gc.collect();torch.cuda.empty_cache()
        initial=weights(model,processor,folder/'smoke_reference');commit()
        reference,_=load(family,initial,False,reference=True)
        if family=='cohere':reference.cpu()
        # Verify both pure PPO and PPO+teacher-forcing anchoring from an identical state.
        rng=torch.cuda.get_rng_state_all();initial_head=copy.deepcopy(tap.head.state_dict())
        cpu_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        # Compare one-update fixed-Train losses; keep this diagnostic out of Dev selection.
        anchor_trials=[]
        for anchor in (0.,.1):
            model.load_state_dict(cpu_weights);tap.head.load_state_dict(initial_head);torch.cuda.set_rng_state_all(rng)
            trial_opt=make_optimizer(model,tap,5e-7 if family=='cohere' else 2e-6)
            baseline=float(ce(model,batch).detach());tap.hidden=None
            result=ppo_update(model,reference,tap,trial_opt,processor,family,batch,selected,passes=2,anchor=anchor)
            after=float(ce(model,batch).detach());tap.hidden=None
            anchor_trials.append({'coefficient':anchor,'ce_before':baseline,'ce_after':after,'ppo':result})
            del trial_opt;gc.collect();torch.cuda.empty_cache()
        del cpu_weights;gc.collect();torch.cuda.empty_cache()
        if anchor_trials[1]['ce_after']>anchor_trials[0]['ce_after']*1.05:raise RuntimeError('Teacher-forcing anchor destabilized the Train probe')
        worst=[max(rows,key=lambda r:float(r['duration']))]
        worst_batch=gpu(prepare(family,processor,worst,readers))
        worst_opt=make_optimizer(model,tap,5e-7 if family=='cohere' else 2e-6)
        torch.cuda.reset_peak_memory_stats()
        worst_ppo=ppo_update(model,reference,tap,worst_opt,processor,family,worst_batch,worst,passes=2,anchor=.1)
        worst_ppo['peak_gpu_gb']=torch.cuda.max_memory_allocated()/1e9
        worst_ppo['complete_audio_seconds']=float(worst[0]['duration'])
        print(json.dumps({'event':'longest_ppo_smoke','family':family,**worst_ppo}),flush=True)
        del worst_batch,worst_opt;gc.collect();torch.cuda.empty_cache()
        ppo_probes=[]
        regular=[r for r in rows if 5<float(r['duration'])<8][:512]
        for count in ((8,16,32) if family=='cohere' else (64,128,256)):
            limits=policy(family,'ppo');limits['max_items']=count
            limits['padded_seconds']=max(192,count*8)
            selected_indices=max((g for update in plan(family,regular,0,limits) for g in update),key=len)
            selected_rows=[regular[i] for i in selected_indices]
            probe_batch=gpu(prepare(family,processor,selected_rows,readers))
            probe_opt=make_optimizer(model,tap,5e-7 if family=='cohere' else 2e-6)
            torch.cuda.reset_peak_memory_stats();tick=time.monotonic()
            try:
                with helper(family).Utilization() as measured_utilization:
                    result=ppo_update(model,reference,tap,probe_opt,processor,family,probe_batch,selected_rows)
                    torch.cuda.synchronize()
                summary=measured_utilization.report() if family=='cohere' else measured_utilization.summary()
                probe={'state':'passed','policy':limits,'records':len(selected_rows),'seconds':time.monotonic()-tick,
                       'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'utilization':summary}
            except torch.cuda.OutOfMemoryError:
                tap.hidden=None;probe_opt.zero_grad(set_to_none=True)
                probe={'state':'oom','policy':limits,'records':len(selected_rows)}
            finally:del probe_batch,probe_opt;gc.collect();torch.cuda.empty_cache()
            ppo_probes.append(probe);print(json.dumps({'event':'ppo_capacity_probe','family':family,**probe}),flush=True)
        safe_ppo=[p for p in ppo_probes if p['state']=='passed' and p['peak_gpu_gb']<torch.cuda.get_device_properties(0).total_memory/1e9*.90]
        if not safe_ppo:raise RuntimeError('No safe PPO policy for ordinary full batches')
        selected_ppo_policy=max(safe_ppo,key=lambda p:p['records']/p['seconds'])['policy']
        del reference;gc.collect();torch.cuda.empty_cache()
        # Representative short/regular/long/longest complete-file batches use the real optimizer.
        opt=make_optimizer(model,tap,5e-6)
        measured=[]
        for scale in ((1.,2.,4.) if family=='cohere' else (1.,2.,4.,6.)):
            limits=policy(family,'sft',scale);case_results=[]
            pools={'short':[r for r in rows if float(r['duration'])<=3],
                   'regular':[r for r in rows if 6<float(r['duration'])<10],
                   'long':[r for r in rows if 25<float(r['duration'])<35],
                   'longest':[max(rows,key=lambda r:float(r['duration']))]}
            for name,pool in pools.items():
                subset=pool[:max(512,limits['max_items'])]
                groups=plan(family,subset,0,limits)
                indices=max((g for update in groups for g in update),key=len)
                chosen=[subset[i] for i in indices]
                values=gpu(prepare(family,processor,chosen,readers));tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                try:
                    opt.zero_grad(set_to_none=True);loss=ce(model,values);loss.backward();tap.hidden=None
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
                    case={'case':name,'state':'passed','records':len(chosen),'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True);tap.hidden=None;case={'case':name,'state':'oom','records':len(chosen)}
                finally:del values;gc.collect();torch.cuda.empty_cache()
                case_results.append(case);print(json.dumps({'event':'soap_memory_probe','family':family,'scale':scale,**case}),flush=True)
            measured.append({'policy':limits,'cases':case_results})
        safe=[r for r in measured if all(c['state']=='passed' and c['peak_gpu_gb']<torch.cuda.get_device_properties(0).total_memory/1e9*.94 for c in r['cases'])]
        if not safe:raise RuntimeError('No safe complete-Train SOAP batch policy')
        selected_policy=max(safe,key=lambda r:next(c['records']/c['seconds'] for c in r['cases'] if c['case']=='regular'))['policy']
        # Round-trip a genuinely updated checkpoint through beam decoding and official scorer later.
        output=weights(model,processor,folder/'smoke_model');commit()
    result={'state':'smoke_passed','gpu':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in model.parameters()),
       'all_parameters_trainable':all(p.requires_grad for p in model.parameters()),'teacher_forced_losses':losses,
       'encoder_weight_max_change':changed,'recovery_loss_difference':abs(actual-expected),'recovery_weight_max_difference':difference,
       'anchor_trials':anchor_trials,'longest_ppo_probe':worst_ppo,'selected_sft_policy':selected_policy,'selected_ppo_policy':selected_ppo_policy,'ppo_capacity_probes':ppo_probes,'memory_probes':measured,
       'checkpoint':str(output),'full_train_records':len(rows),'ppo_has_learned_value_head':True,
       'ppo_has_sampled_rollouts_and_old_reference_policies':True,'teacher_forcing_ppo_anchor':.1}
    write(base_folder/'smoke.json',result);commit();return result



def split_for_loss_budget(batch,budget):
    width=batch['labels'].shape[1]
    if width>budget:raise RuntimeError('One complete transcript exceeds the loss budget')
    count=max(1,budget//width)
    for start in range(0,len(batch['labels']),count):
        yield {key:value[start:start+count] for key,value in batch.items()}


def verify_shared_gpu(family,commit,schedule_score):
    folder=ROOT/family
    previous=json.loads((folder/'smoke.json').read_text())
    if previous['state']!='smoke_passed' or previous['recovery_weight_max_difference']!=0:raise RuntimeError('Prior validated SOAP/PPO probes required')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(8);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    _,rows=data(family);parent=folder/'initial'
    model,processor=load(family,parent if parent.exists() else None)
    if not parent.exists():weights(model,processor,parent);commit()
    attempt=folder/'inline_verifications'/str(time.time_ns());attempt.mkdir(parents=True,exist_ok=True)
    jobs={}
    def assess(checkpoint,label):
        for beams in (1,4,8):
            tag=f'{attempt.name}_{label}_beam{beams}_shared_gpu_v3'
            decode(family,str(checkpoint),tag,beams,32,commit,model=model)
            jobs[f'{label}_beam{beams}']={'tag':tag,'score_call_id':schedule_score(tag,32)}
            model.train();freeze_bn(model)
    assess(parent,'parent')
    selected=sorted([r for r in rows if 2<float(r['duration'])<5],key=lambda r:r['id'])[:4]
    opt=make_optimizer(model,None,5e-6 if family=='cohere' else 1e-5)
    with ThreadPoolExecutor(128) as readers:batch=gpu(prepare(family,processor,selected,readers))
    named=next((name,p) for name,p in model.named_parameters() if 'encoder' in name and p.ndim==2)
    before=named[1].detach().cpu().clone()
    opt.zero_grad(set_to_none=True);loss_before=ce(model,batch);loss_before.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
    updated=weights(model,processor,attempt/'updated');commit()
    trained_probe=named[1].detach().cpu().clone()
    assess(updated,'updated')
    if not torch.equal(trained_probe,named[1].detach().cpu()):raise RuntimeError('Evaluation mutated training weights')
    # Prove training still backpropagates correctly after inline beam decoding.
    loss_after=ce(model,batch);loss_after.backward()
    after_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    if not torch.isfinite(loss_after):raise RuntimeError('Teacher forcing failed after shared-GPU evaluation')
    opt.step();opt.zero_grad(set_to_none=True)
    changed=float((before-named[1].detach().cpu()).abs().max())
    if not changed:raise RuntimeError('Inline evaluation broke model training')
    result={**previous,'checkpoint':str(updated),'evaluation_execution':'training_gpu_inline_fp32_v3','inline_score_jobs':jobs,
       'inline_training_check':{'ce_before':float(loss_before.detach()),'ce_after_evaluation':float(loss_after.detach()),
          'gradient_norm':float(norm),'post_eval_gradient_norm':float(after_norm),'encoder_weight_max_change':changed,
          'evaluation_did_not_mutate_weights':True,'same_gpu_for_training_and_evaluation':True}}
    write(folder/'shared_gpu_smoke.json',result);commit();return result


def train(family,commit,schedule_score,smoke=False):
    if smoke:return verify_balanced(family,commit)
    folder=ROOT/family;folder.mkdir(parents=True,exist_ok=True)
    checked=json.loads((folder/'preflight.json').read_text())
    if checked['state']!='passed' or checked.get('evaluation_execution')!='balanced_fast_rl_fp32_v5':raise RuntimeError('Shared-GPU end-to-end preflight required before production')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(8);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    report,rows=data(family)
    rows,balance=balanced_rows(rows,SEED)
    write(folder/'balanced_sampling.json',balance);commit()
    phases=[('sft',1 if family=='cohere' else 3),('ppo',1 if family=='cohere' else 3)]
    config={'family':family,'phases':phases,'records':len(rows),'seed':SEED,'optimizer':'one-sided 64-row blocked SOAP',
       'precision':'all FP32 weights, gradients, covariance and moments; BF16 autocast',
       'sft_policy':checked['smoke']['selected_sft_policy'],'ppo_policy':checked['smoke']['selected_ppo_policy'],
       'sft_peak_lr':5e-6 if family=='cohere' else 1e-5,'ppo_peak_lr':5e-7 if family=='cohere' else 2e-6,
       'ppo_reuse_passes':1,'rl_algorithm':'single-update clipped sequence REINFORCE; short <=3s RLOO k2; longer historical duration EMA baseline','reference_precision':'resident frozen BF16','short_reward':'unclipped insertion/deletion/substitution + CER, empty, capped and <=3s mismatch penalties', 'balanced_sampling':balance,'ppo_clip':.2,'reference_kl_coefficient':.02,
       'teacher_forced_ppo_coefficient':.1,'reward':'negative min-over-Train-references (.6*S/N + .9*D/N + I/N + .3*rawCER + .15 short nonexact + .5 empty + .25 capped); no edit-rate saturation; final Dev uses official SCTK',
       'data_sha256':report['cache_sha256'],'source_hashes':{n:digest(Path('/app')/n) for n in ('asr_soap.py','asr_ppo.py','asr_balanced_worker.py','asr_balanced_rl.py')},
       'evaluation_execution':'balanced_fast_rl_fp32_v5','evaluation_batching':{'tiny_max_records':256,'tiny_padded_audio_seconds':2048,'cohere_max_records':32},'safe_padded_loss_tokens':24576 if family=='tiny' else 2048,'feature_prefetch_updates':4,'dev1000_every_optimizer_updates':1000,'full_dev_every_epoch':True,'full_dev_timing':'after_all_fitting','full_dev_final_beams':[1,4,8]}
    config_path=folder/'config.json'
    migrated=False
    if config_path.exists():
        if json.loads(json.dumps(config))!=json.loads(config_path.read_text()):raise RuntimeError('Balanced recipe changed on resume')
    else:write(config_path,config);commit()
    latest_path=folder/'latest.json';latest=json.loads(latest_path.read_text()) if latest_path.exists() else None
    phase_index=epoch=cursor=step=0;jobs={};pending=None;rl_baselines={}
    initial=folder/'initial'
    model,processor=load(family,folder/latest['checkpoint'] if latest else (initial if initial.exists() else None))
    if not initial.exists():weights(model,processor,initial);commit()
    if latest:
        phase_index,epoch,cursor,step=(latest[k] for k in ('phase_index','epoch','cursor','step'))
        if digest(folder/latest['checkpoint']/'model.safetensors')!=latest['weights_sha256'] or digest(folder/latest['checkpoint']/'trainer.pt')!=latest['trainer_sha256']:raise RuntimeError('Recovery checkpoint integrity failed')
        saved=torch.load(folder/latest['checkpoint']/'trainer.pt',map_location='cpu',weights_only=False)
        jobs=saved['jobs'];pending=saved['pending'];rl_baselines=saved.get('rl_baselines',{})
        if latest.get('bootstrap'):jobs={};pending=None
        if migrated:
            write(folder/'evaluation_jobs_before_shared_gpu.json',jobs);jobs={};pending=None
    plans={}
    for i,(phase,epochs) in enumerate(phases):
        limits=config['sft_policy'] if phase=='sft' else config['ppo_policy']
        plans[phase]=[plan(family,rows,e,limits) for e in range(epochs)]
        for e,updates in enumerate(plans[phase]):
            seen=[index for update in updates for group in update for index in group]
            if len(seen)!=len(rows) or len(set(seen))!=len(rows):raise RuntimeError('Incomplete or duplicated epoch coverage')
    deadline=time.monotonic()+19*3600
    tap=None
    def schedule(checkpoint,tag,beams=1,limit=0,reuse_current=True):
        tag=tag+'_balanced_v5'
        if tag in jobs:return
        # Only SCTK scoring leaves this GPU; preserve training RNG and mode.
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        mode=model.training
        try:
            decoded=decode(family,str(checkpoint),tag,beams,limit,commit,model=model if reuse_current else None)
        finally:
            model.train(mode);freeze_bn(model)
            if tap:tap.hidden=None
            random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
            gc.collect();torch.cuda.empty_cache()
        jobs[tag]={'call_id':schedule_score(tag,limit),'checkpoint':str(checkpoint),'beams':beams,'limit':limit,
                   'execution':'sequential on the training GPU; CPU-only scoring'}
        write(folder/'evaluation_jobs.json',jobs);commit()
    # Matched-parent preflight already passed. Never block optimizer resumption on baselines.
    while phase_index<len(phases):
        phase,epochs=phases[phase_index];peak=config[phase+'_peak_lr']
        tap=None
        opt=make_optimizer(model,tap,peak)
        reference=None
        if phase=='ppo':
            reference,_=load(family,folder/'snapshots/sft_final',False,reference='bf16')
        if latest and latest['phase_index']==phase_index:
            expected_names=[n for n,_ in model.named_parameters()]+(['critic.weight','critic.bias'] if tap else [])
            if saved['parameter_names']!=expected_names:raise RuntimeError('Optimizer parameter order changed')
            opt.load_state_dict(saved['optimizer'])
            if tap:tap.head.load_state_dict(saved['critic'])
            random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);del saved
        def save(state):
            checkpoint=f'recovery/p{phase_index}_e{epoch}_c{cursor}_s{step}'
            target=folder/checkpoint
            if not target.exists():
                weights(model,processor,target)
                torch.save({'optimizer':cpu_optimizer_state(opt),'critic':tap.head.state_dict() if tap else None,
                   'parameter_names':[n for n,_ in model.named_parameters()]+(['critic.weight','critic.bias'] if tap else []),'jobs':jobs,'pending':pending,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                   'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'rl_baselines':rl_baselines},target/'trainer.pt')
            record={'state':state,'phase_index':phase_index,'phase':phase,'epoch':epoch,'cursor':cursor,'step':step,
                  'checkpoint':checkpoint,'weights_sha256':digest(target/'model.safetensors'),'trainer_sha256':digest(target/'trainer.pt')}
            write(latest_path,record);commit()
            previous=sorted((folder/'recovery').iterdir(),key=lambda p:p.stat().st_mtime)
            for old in previous[:-2]:
                if old!=target:shutil.rmtree(old)
            commit();return record
        save('training')
        with helper(family).Utilization() as utilization,ThreadPoolExecutor(128) as readers,ThreadPoolExecutor(4) as features:
            while epoch<epochs:
                updates=plans[phase][epoch];total=sum(map(len,plans[phase]))
                # A checkpoint at the end of a phase still completes its missing evaluations on resume.
                if pending:
                    for tag,beam,limit in pending['conditions']:
                        if limit:schedule(pending['checkpoint'],tag,beam,limit)
                    pending=None
                if phase=='sft':
                    queue={}
                    def submit(pos):
                        groups=safe_groups(rows,updates[pos],max_items=16,padded_seconds=256,padded_tokens=2048) if family=='cohere' else updates[pos]
                        return [features.submit(prepare,family,processor,[rows[i] for i in group],readers) for group in groups]
                    for i in range(cursor,min(cursor+4,len(updates))):queue[i]=submit(i)
                while cursor<len(updates):
                    started=time.monotonic();step_before=step;groups=updates[cursor];chosen=[rows[i] for group in groups for i in group]
                    phase_step=sum(map(len,plans[phase][:epoch]))+cursor
                    warmup=max(20,min(200,int(total*.05)));fraction=min(1.,max(0.,(phase_step-warmup)/max(1,total-warmup)))
                    lr=peak*min(1.,(phase_step+1)/warmup)*(.1+.9*.5*(1+math.cos(math.pi*fraction)))
                    for group in opt.param_groups:group['lr']=lr
                    if phase=='sft':
                        futures=queue.pop(cursor)
                        if cursor+4<len(updates):queue[cursor+4]=submit(cursor+4)
                        waiting=time.monotonic()
                        prepared=[future.result() for future in futures]
                        wait=time.monotonic()-waiting
                        tokens=sum(int((batch['labels']!=-100).sum()) for batch in prepared)
                        opt.zero_grad(set_to_none=True);loss_value=0.;compute_microbatches=0
                        for full_batch in prepared:
                            for cpu_batch in split_for_loss_budget(full_batch,config['safe_padded_loss_tokens']):
                                tick=time.monotonic();batch=gpu(cpu_batch);wait+=time.monotonic()-tick
                                count=int((batch['labels']!=-100).sum());loss=ce(model,batch)
                                if not torch.isfinite(loss):raise RuntimeError('Nonfinite teacher-forced CE')
                                (loss*(count/tokens)).backward();loss_value+=float(loss.detach())*count/tokens
                                compute_microbatches+=1;del batch,loss
                        del prepared
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
                        metrics={'loss':loss_value,'gradient_norm':float(norm),'teacher_forcing':True,'valid_tokens':tokens,'data_wait_seconds':wait,'compute_microbatches':compute_microbatches}
                        step+=1
                    else:
                        # Each duration microbatch is an on-policy rollout and two PPO updates.
                        results=[];opt.zero_grad(set_to_none=True)
                        rollout_groups=safe_groups(rows,groups,max_items=16,padded_seconds=192,padded_tokens=2048) if family=='cohere' else groups
                        for group in rollout_groups:
                            selected=[rows[i] for i in group];batch=gpu(prepare(family,processor,selected,readers))
                            results.append(fast_update(model,reference,opt,processor,family,batch,selected,rl_baselines,ce,freeze_bn,accumulate=True,loss_scale=len(selected)/len(chosen)));del batch
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);step+=1
                        metrics={'loss':sum(r['loss']*len(group) for r,group in zip(results,rollout_groups))/len(chosen),'gradient_norm':float(norm),'rollouts':results,'teacher_forced_anchor':.1,'optimizer_updates':1}
                    cursor+=1;torch.cuda.synchronize()
                    summary=utilization.report() if family=='cohere' else utilization.summary()
                    bins={label:sum((lo<float(r['duration'])<=hi) for r in chosen) for label,lo,hi in [('<=3',0,3),('3-8',3,8),('8-20',8,20),('>20',20,1000)]}
                    event(folder,{'event':'optimizer_update','family':family,'phase':phase,'epoch':epoch+1,'cursor':cursor,'updates_in_epoch':len(updates),'step':step,
                         'lr':lr,'records':len(chosen),'duration_bins':bins,'update_seconds':time.monotonic()-started,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'utilization':summary,**metrics})
                    if cursor%100==0 or (phase_index==0 and epoch==0 and cursor==25):save('training')
                    if step//1000>step_before//1000:
                        snapshot=weights(model,processor,folder/'snapshots'/f'step_{step:07d}');commit();schedule(snapshot,f'step_{step:07d}_dev1000',1,1000)
                    if time.monotonic()>deadline: return save('time_slice')
                tag=f'{phase}_epoch_{epoch+1:02d}';snapshot=weights(model,processor,folder/'snapshots'/tag)
                final=epoch+1==epochs
                conditions=[(tag+'_full_beam1',1,0)]
                if final:conditions.extend((tag+f'_full_beam{b}',b,0) for b in (4,8))
                pending={'checkpoint':str(snapshot),'conditions':conditions};save('epoch_complete')
                # Immutable epoch snapshots are evaluated after all SFT/PPO fitting.
                pending=None;epoch+=1;cursor=0
                if final and phase=='sft':
                    final_path=folder/'snapshots/sft_final'
                    if not final_path.exists():shutil.copytree(snapshot,final_path);commit()
            del opt
            if reference:del reference
            if tap:tap.hook.remove();del tap
        phase_index+=1;epoch=cursor=0;latest=None;gc.collect();torch.cuda.empty_cache()
        # Phase-boundary recovery will be written by the next phase before its first update.
        if phase_index<len(phases):
            # Existing last SFT recovery resumes through phase completion safely after a crash.
            pass
    result={'state':'training_complete_evaluation_pending','family':family,'step':step,'phases':phases,'evaluation_jobs':jobs,
        'final_checkpoint':str(snapshot),'note':'All fitting completed; full-Dev epoch and beam evaluations now run sequentially on this model GPU.'}
    write(folder/'result.json',result);commit();return result


def finalize_evaluations(family,commit,schedule_score):
    folder=ROOT/family;result=json.loads((folder/'result.json').read_text())
    if result['state']=='complete':return result
    jobs_path=folder/'evaluation_jobs.json'
    jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    conditions=[(folder/'initial','initial_full_beam1',1)]
    for phase,epochs in result['phases']:
        for epoch in range(1,epochs+1):
            tag=f'{phase}_epoch_{epoch:02d}';snapshot=folder/'snapshots'/tag
            if not snapshot.exists():raise RuntimeError('Missing immutable epoch checkpoint')
            conditions.append((snapshot,tag+'_full_beam1',1))
            if epoch==epochs:conditions.extend((snapshot,tag+f'_full_beam{b}',b) for b in (4,8))
    deadline=time.monotonic()+19*3600
    for checkpoint,tag,beams in conditions:
        tag+='_balanced_v5'
        if tag in jobs:continue
        decoded=decode(family,str(checkpoint),tag,beams,0,commit,deadline=deadline)
        if decoded.get('state')=='time_slice':return {'state':'time_slice','stage':'final_evaluation'}
        jobs[tag]={'call_id':schedule_score(tag,0),'checkpoint':str(checkpoint),'beams':beams,'limit':0,
                   'execution':'after fitting, sequential on this model GPU; CPU-only scoring'}
        write(jobs_path,jobs);commit();gc.collect();torch.cuda.empty_cache()
        if time.monotonic()>deadline:return {'state':'time_slice','stage':'final_evaluation'}
    result.update(state='complete',evaluation_jobs=jobs,note='Fitting and all decoding complete; official CPU SCTK scoring tracked separately.')
    write(folder/'result.json',result);commit();return result


def decode(family,checkpoint,tag,beams,limit,commit,model=None,deadline=None):
    import glm_asr_nano_dev_worker as official
    folder=ROOT/family/'evaluations'/tag/('full' if not limit else f'sample_{limit}');folder.mkdir(parents=True,exist_ok=True)
    rows=official.manifest_rows(limit)
    if model is None:model,processor=load(family,checkpoint,False,reference=True)
    elif family=='cohere':
        from transformers import AutoProcessor
        processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
    else:processor=helper(family).processor_for(checkpoint)
    model.eval()
    config={'checkpoint':checkpoint,'weights_sha256':digest(Path(checkpoint)/'model.safetensors'),'beams':beams,
       'length_penalty':1.,'do_sample':False,'records':len(rows),'manifest_sha256':official.SOURCE_SHA256,
       'chunking':'native35s overlap/reassembly' if family=='cohere' else '20s nonoverlapping final windows',
       'decoder_dtype':'FP32 weights / BF16 autocast; shared training GPU','record_batch_limit':max(1,(256 if family=='tiny' else 32)//beams),'native_chunk_batch_limit':max(1,(256 if family=='tiny' else 32)//beams),'padded_audio_seconds':2048 if family=='tiny' else 256,'generation_cap':'512, retry unfinished at 1000; all capped and empty predictions retained'}
    path=folder/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:raise RuntimeError('Decode protocol differs on resume')
    write(path,config);journal=folder/'segments.jsonl'
    if journal.exists():
        raw=journal.read_bytes()
        if raw and not raw.endswith(b'\n'):journal.write_bytes(raw[:raw.rfind(b'\n')+1])
    done=official.load_progress(journal,{(r['id'],0) for r in rows});remaining=sorted([r for r in rows if (r['id'],0) not in done],key=lambda r:float(r['duration']))
    groups=[];batch=[]
    for row in remaining:
        if batch and (len(batch)>=max(1,(256 if family=='tiny' else 32)//beams) or (len(batch)+1)*float(row['duration'])>(2048 if family=='tiny' else 256)):groups.append(batch);batch=[]
        batch.append(row)
    if batch:groups.append(batch)
    started=time.monotonic()
    with ThreadPoolExecutor(64) as readers,journal.open('a') as stream,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for records in groups:
            if family=='cohere':
                from cohere_decoding import reassemble_english
                audio=list(readers.map(official.read_audio,[{'id':r['id'],'path':r['audio_filepath'],'duration':float(r['duration'])} for r in records]))
                inputs=processor(audio,sampling_rate=16000,language='en',punctuation=True,return_tensors='pt');chunks=inputs.pop('audio_chunk_index')
                texts=[];flags=[]
                for start in range(0,len(chunks),max(1,32//beams)):
                    group=gpu({k:v[start:start+max(1,32//beams)] for k,v in inputs.items()});prompt=group['decoder_input_ids'].shape[1]
                    output=model.generate(**group,do_sample=False,num_beams=beams,length_penalty=1.,max_new_tokens=512,use_cache=True)
                    for j,sequence in enumerate(output.cpu().tolist()):
                        if model.config.eos_token_id not in sequence[prompt:]:
                            one={k:v[j:j+1] for k,v in group.items()}
                            sequence=model.generate(**one,do_sample=False,num_beams=beams,length_penalty=1.,max_new_tokens=1000,use_cache=True)[0].cpu().tolist()
                        texts.append(processor.tokenizer.decode(sequence,skip_special_tokens=True));flags.append(model.config.eos_token_id not in sequence[prompt:])
                    del output,group
                merged=reassemble_english(texts,chunks);capped=[any(flags[i] for i,(record,_) in enumerate(chunks) if record==j) for j in range(len(records))]
            else:
                from moonshine_tiny_worker import read_audio
                units=[]
                for row in records:
                    for offset in range(0,round(float(row['duration'])*16000),320000):
                        count=min(320000,round(float(row['duration'])*16000)-offset)
                        units.append({**row,'offset_samples':offset,'sample_count':count,'duration':count/16000,'record_index':records.index(row)})
                texts=[[] for _ in records];capped=[False]*len(records)
                for start in range(0,len(units),max(1,256//beams)):
                    selected=units[start:start+max(1,256//beams)];audio=list(readers.map(read_audio,selected))
                    audio=[np.pad(a,(0,max(0,1280-len(a)))) for a in audio]
                    inputs=gpu(processor(audio,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt'))
                    output=model.generate(**inputs,do_sample=False,num_beams=beams,length_penalty=1.,max_new_tokens=512,use_cache=True)
                    for i,sequence in enumerate(output.cpu().tolist()):
                        if model.config.eos_token_id not in sequence[1:]:
                            one={k:v[i:i+1] for k,v in inputs.items()}
                            sequence=model.generate(**one,do_sample=False,num_beams=beams,length_penalty=1.,max_new_tokens=1000,use_cache=True)[0].cpu().tolist()
                        record=selected[i]['record_index'];texts[record].append(processor.tokenizer.decode(sequence,skip_special_tokens=True));capped[record]|=model.config.eos_token_id not in sequence[1:]
                    del inputs,output
                merged=[' '.join(parts).strip() for parts in texts]
            for row,text,flag in zip(records,merged,capped):
                value={'id':row['id'],'index':0,'text':text,'generation_capped':flag};stream.write(json.dumps(value)+'\n');done[(row['id'],0)]=value
            if len(done)%(1024 if family=='tiny' else 256)<len(records) or len(done)==len(rows):
                stream.flush();os.fsync(stream.fileno())
                progress={'state':'decoded' if len(done)==len(rows) else 'decoding','completed':len(done),'records':len(rows),'beams':beams,'seconds':time.monotonic()-started,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
                write(folder/'status.json',progress);commit();print(json.dumps({'event':'dev_beam_decode','family':family,'tag':tag,**progress}),flush=True)
            if deadline is not None and time.monotonic()>deadline and len(done)<len(rows):
                stream.flush();os.fsync(stream.fileno());commit()
                return {'state':'time_slice','completed':len(done),'records':len(rows)}
    if len(done)!=len(rows):raise RuntimeError('Incomplete Dev coverage')
    return {'family':family,'tag':tag,'records':len(rows),'beams':beams,'checkpoint':checkpoint}


def verify_balanced(family,commit):
    """Real complete-file SFT, solver-refresh, short RLOO and long RL updates."""
    folder=ROOT/family;bootstrap=json.loads((folder/'bootstrap.json').read_text())
    checkpoint=Path(bootstrap['checkpoint'])
    if digest(checkpoint/'model.safetensors')!=bootstrap['weights_sha256'] or digest(checkpoint/'trainer.pt')!=bootstrap['trainer_sha256']:raise RuntimeError('Bootstrap integrity failed')
    previous=json.loads((PARENTS[family].parent/'asr_second_order_20261021_v1'/family/'preflight.json').read_text())
    _,rows=data(family);_,balance=balanced_rows(rows,SEED)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(8)
    model,processor=load(family,checkpoint);opt=make_optimizer(model,None,5e-7 if family=='cohere' else 2e-6)
    saved=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
    opt.load_state_dict(saved['optimizer']);del saved
    # Exercise the actual resumed eigensolver refresh with every optimizer allocation resident.
    for state in opt.state.values():state['step']=119
    regular=sorted([r for r in rows if 5<float(r['duration'])<=8],key=lambda r:r.get('record_id',r.get('id')))[:(64 if family=='cohere' else 256)]
    shortest=sorted([r for r in rows if float(r['duration'])<=2],key=lambda r:r.get('record_id',r.get('id')))[:4]
    longest=[max(rows,key=lambda r:float(r['duration']))]
    before=next(p for n,p in model.named_parameters() if 'encoder' in n and p.ndim==2)
    before_copy=before.detach().cpu().clone();sft=[]
    with ThreadPoolExecutor(64) as readers:
        for label,selected in [('regular',regular),('longest',longest)]:
            groups=safe_groups(selected,[list(range(len(selected)))],max_items=16,padded_seconds=256,padded_tokens=2048) if family=='cohere' else [list(range(len(selected)))]
            prepared=[prepare(family,processor,[selected[i] for i in group],readers) for group in groups]
            tokens=sum(int((b['labels']!=-100).sum()) for b in prepared);opt.zero_grad(set_to_none=True);loss_value=0.;tick=time.monotonic()
            for cpu_batch in prepared:
                for part in split_for_loss_budget(cpu_batch,2048 if family=='cohere' else 24576):
                    batch=gpu(part);count=int((batch['labels']!=-100).sum());loss=ce(model,batch)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite balanced SFT smoke')
                    (loss*count/tokens).backward();loss_value+=float(loss.detach())*count/tokens;del batch,loss
            del prepared
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
            value={'case':label,'records':len(selected),'max_duration':max(float(r['duration']) for r in selected),'loss':loss_value,'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
            sft.append(value);print(json.dumps({'event':'balanced_sft_preflight','family':family,**value}),flush=True)
        change=float((before.detach().cpu()-before_copy).abs().max())
        if not change:raise RuntimeError('Encoder failed to learn')
        # Reference is immutable bootstrap, deliberately stored in BF16 only for inference.
        reference,_=load(family,checkpoint,False,reference='bf16');baseline={};rl=[]
        for label,selected in [('short',shortest),('regular',regular[:8]),('longest',longest)]:
            batch=gpu(prepare(family,processor,selected,readers));torch.cuda.reset_peak_memory_stats()
            with helper(family).Utilization() as utilization:
                if label=='regular':
                    opt.zero_grad(set_to_none=True)
                    fast_update(model,reference,opt,processor,family,batch,selected,baseline,ce,freeze_bn,accumulate=True,loss_scale=.5)
                    metrics=fast_update(model,reference,opt,processor,family,batch,selected,baseline,ce,freeze_bn,accumulate=True,loss_scale=.5)
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
                    metrics.update(optimizer_updates=1,gradient_norm=float(norm),accumulation_verified=True)
                else:
                    metrics=fast_update(model,reference,opt,processor,family,batch,selected,baseline,ce,freeze_bn,verify_sampling=label=='short')
                torch.cuda.synchronize()
            measured=utilization.report() if family=='cohere' else utilization.summary()
            metrics.update(case=label,records=len(selected),max_duration=max(float(r['duration']) for r in selected),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,utilization=measured)
            if metrics['peak_gpu_gb']>torch.cuda.get_device_properties(0).total_memory/1e9*.97:raise RuntimeError('Insufficient RL memory headroom')
            rl.append(metrics);print(json.dumps({'event':'balanced_rl_preflight','family':family,**metrics}),flush=True);del batch
    result={'state':'smoke_passed','gpu':torch.cuda.get_device_name(),'all_parameters_trainable':all(p.requires_grad for p in model.parameters()),'encoder_weight_max_change':change,
        'selected_sft_policy':previous['smoke']['selected_sft_policy'],'selected_ppo_policy':previous['smoke']['selected_ppo_policy'],
        'safe_sft_forward':{'max_items':16,'padded_seconds':256,'padded_tokens':2048} if family=='cohere' else {'padded_loss_tokens':24576},
        'balanced_sampling':balance,'solver_refresh_step_exercised':120,'sft_probes':sft,'rl_probes':rl,
        'source_hashes':{n:digest(Path('/app')/n) for n in ('asr_soap.py','asr_ppo.py','asr_balanced_worker.py','asr_balanced_rl.py')}}
    write(folder/'balanced_smoke.json',result);commit();return result
