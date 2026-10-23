"""Balanced Train draws and bounded-workspace, critic-free sequence policy gradients.

RLOO: https://arxiv.org/abs/2402.14740
REINFORCE++: https://arxiv.org/abs/2501.03262
MWER for ASR: https://arxiv.org/abs/1712.01818
The hybrid below is a project-specific adaptation, not a reproduction of a paper.
"""
from collections import Counter
import math
import random
import torch
from torch.utils.checkpoint import checkpoint
from rapidfuzz.distance import Levenshtein

BOUNDARIES=(2,3,5,8,12,20,35,float('inf'))
LABELS=('<=2','2-3','3-5','5-8','8-12','12-20','20-35','>35')


def bucket(seconds):
    if not math.isfinite(float(seconds)) or float(seconds)<=0:raise ValueError('Invalid duration')
    return next(i for i,limit in enumerate(BOUNDARIES) if float(seconds)<=limit)


def balanced_rows(rows,seed):
    groups=[[] for _ in LABELS]
    for index,row in enumerate(rows):groups[bucket(row['duration'])].append(index)
    if any(not g for g in groups):raise ValueError('Every balanced bucket must have Train data')
    target=max(map(len,groups));rng=random.Random(seed);indices=[];counts=[]
    for label,group in zip(LABELS,groups):
        chosen=[]
        while len(chosen)<target:
            cycle=group.copy();rng.shuffle(cycle);chosen.extend(cycle[:target-len(chosen)])
        frequencies=Counter(chosen)
        if set(frequencies)!=set(group) or max(frequencies.values())-min(frequencies.values())>1:raise RuntimeError('Uneven within-bucket repetition')
        indices.extend(chosen);counts.append({'bucket':label,'original':len(group),'draws':target,'share':1/len(groups),
            'minimum_repeats':min(frequencies.values()),'maximum_repeats':max(frequencies.values()),
            'original_hours':sum(float(rows[i]['duration']) for i in group)/3600,
            'draw_hours':sum(float(rows[i]['duration']) for i in chosen)/3600})
    if set(indices)!=set(range(len(rows))):raise RuntimeError('Dropped original Train recording')
    return [rows[i] for i in indices],{'unique_records':len(rows),'draws_per_epoch':len(indices),'buckets':counts,
        'definition':'equal record draws, not equal audio hours or token gradients; tails merged by explicit user choice'}


def safe_groups(rows,groups,max_items=32,padded_seconds=256,padded_tokens=4096):
    """Split planned draws only; the original update's full token denominator survives."""
    result=[]
    for group in groups:
        current=[];seconds=width=0
        for i in group:
            row=rows[i];duration=float(row['duration']);tokens=len(row['tokens'])+len(row.get('decoder_context',[]))+8
            count=len(current)+1
            if current and (count>max_items or count*max(seconds,duration)>padded_seconds or count*max(width,tokens)>padded_tokens):
                result.append(current);current=[];seconds=width=0
            current.append(i);seconds=max(seconds,duration);width=max(width,tokens)
        if current:result.append(current)
    if [i for g in result for i in g]!=[i for g in groups for i in g]:raise RuntimeError('Microbatch split changed draws')
    return result


def vocabulary_ce(logits,labels,chunk=128):
    """Exact FP32 CE with recomputed 128-token softmax workspaces at backward."""
    if logits.shape[:-1]!=labels.shape:raise ValueError('Misaligned CE targets')
    flat=logits.reshape(-1,logits.shape[-1]);targets=labels.reshape(-1)
    count=(targets!=-100).sum()
    if not count:raise ValueError('No valid CE targets')
    def loss(x,y):return torch.nn.functional.cross_entropy(x.float(),y,ignore_index=-100,reduction='sum')
    total=logits.new_zeros((),dtype=torch.float32)
    for start in range(0,len(targets),chunk):
        x,y=flat[start:start+chunk],targets[start:start+chunk]
        total=total+(checkpoint(loss,x,y,use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else loss(x,y))
    return total/count


def selected_logprobs(logits,actions,chunk=128):
    if logits.shape[:-1]!=actions.shape:raise ValueError('Misaligned sampled actions')
    shape=actions.shape;flat=logits.reshape(-1,logits.shape[-1]);targets=actions.reshape(-1)
    def select(x,y):
        x=x.float();return x.gather(1,y[:,None]).squeeze(1)-torch.logsumexp(x,-1)
    pieces=[]
    for start in range(0,len(targets),chunk):
        x,y=flat[start:start+chunk],targets[start:start+chunk]
        pieces.append(checkpoint(select,x,y,use_reentrant=False) if torch.is_grad_enabled() and x.requires_grad else select(x,y))
    return torch.cat(pieces).reshape(shape)


def transcript_reward(hyp,refs,seconds,capped=False):
    """Train-only, un-clipped edit penalties; legitimate reference repetitions survive."""
    words=hyp.split();candidates=[]
    for ref in refs:
        reference=ref.split();n=max(1,len(reference));ops=Levenshtein.editops(reference,words)
        counts=Counter(op.tag for op in ops)
        substitutions=counts['replace']/n;deletions=counts['delete']/n;insertions=counts['insert']/n
        cer=Levenshtein.distance(''.join(reference),''.join(words))/max(1,len(''.join(reference)))
        exact=reference==words
        penalty=.6*substitutions+.9*deletions+insertions+.3*cer
        if float(seconds)<=3 and not exact:penalty+=.15
        if not words and reference:penalty+=.5
        if capped:penalty+=.25
        candidates.append((-penalty,{'wer':substitutions+deletions+insertions,'cer':cer,
            'substitutions':counts['replace'],'deletions':counts['delete'],'insertions':counts['insert'],
            'exact':exact,'empty':not words,'capped':bool(capped)}))
    if not candidates:raise ValueError('Missing Train references')
    return max(candidates,key=lambda item:item[0])


def advantages_for(task,logp,reference,mask,groups,baselines,bucket_ids,beta=.02):
    """RLOO for two short responses; action-independent historical EMA otherwise."""
    kl=((logp-reference)*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    returns=task-beta*kl
    advantages=torch.empty_like(returns)
    for group in groups:
        if len(group)>1:
            values=returns[group];advantages[group]=values-(values.sum()-values)/(len(group)-1)
        else:
            i=group[0];advantages[i]=returns[i]-float(baselines.get(str(bucket_ids[i]),0.))
    # No within-small-batch mean centering: one bad single-item rollout must retain signal.
    scale=advantages.detach().square().mean().sqrt().clamp_min(.1)
    advantages=(advantages/scale).clamp(-5,5)
    for b in set(bucket_ids):
        ids=[i for i,value in enumerate(bucket_ids) if value==b]
        value=float(returns[ids].detach().mean());key=str(b)
        baselines[key]=.95*float(baselines.get(key,0.))+.05*value
    return advantages.detach(),returns.detach(),kl.detach()


def sequence_objective(logp,old_logp,mask,advantages,clip=.2):
    logratio=logp-old_logp;ratio=logratio.exp()
    per_token=-torch.minimum(ratio*advantages[:,None],ratio.clamp(1-clip,1+clip)*advantages[:,None])
    # Every sampled transcript contributes once, independent of its length.
    loss=((per_token*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
    return loss,{'approx_kl':float(((((ratio-1)-logratio)*mask).sum()/mask.sum()).detach()),
                 'policy_loss':float(loss.detach()),'advantage_mean':float(advantages.mean())}


def fast_update(model,reference,opt,processor,family,batch,rows,baselines,ce,freeze_bn,anchor=.1,verify_sampling=False,accumulate=False,loss_scale=1.):
    """One on-policy actor update; two sampled alternatives only for <=3s clips."""
    import copy,time
    from asr_ppo import response_mask
    from normalize_hyp import normalize_text
    started=time.monotonic();device=next(model.parameters()).device
    acoustic={k:v for k,v in batch.items() if k not in ('labels','decoder_input_ids','decoder_attention_mask')}
    prompt=processor.get_decoder_prompt_ids(language='en',punctuation=True) if family=='cohere' else [model.config.decoder_start_token_id or model.config.bos_token_id]
    prompt=torch.tensor(prompt,device=device,dtype=torch.long).unsqueeze(0).expand(len(rows),-1);prefix=prompt.shape[1]
    copies=2 if max(float(r['duration']) for r in rows)<=3 else 1
    context=getattr(model.config,'max_position_embeddings',1024) if family=='cohere' else 2048
    cap=min(context-prefix,max(32,2*max(len(r['tokens']) for r in rows)+16))
    config=copy.deepcopy(model.generation_config)
    for key,value in {'do_sample':True,'num_beams':1,'temperature':1.,'top_k':0,'top_p':1.,'typical_p':1.,
        'repetition_penalty':1.,'no_repeat_ngram_size':0,'min_length':0,'min_new_tokens':0,
        'forced_bos_token_id':None,'forced_eos_token_id':None,'suppress_tokens':None,'begin_suppress_tokens':None,'forced_decoder_ids':None}.items():setattr(config,key,value)
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        generated=model.generate(**acoustic,decoder_input_ids=prompt,generation_config=config,max_new_tokens=cap,
            num_return_sequences=copies,use_cache=True,return_dict_in_generate=verify_sampling,output_scores=verify_sampling)
    sequences=(generated.sequences if verify_sampling else generated).detach();actions=sequences[:,prefix:]
    mask=response_mask(actions,model.config.eos_token_id)
    expand=torch.arange(len(rows),device=device).repeat_interleave(copies)
    expanded={k:v.index_select(0,expand) for k,v in acoustic.items()}
    expanded_rows=[r for r in rows for _ in range(copies)]
    groups=[list(range(i*copies,(i+1)*copies)) for i in range(len(rows))]
    def score(current):
        inputs={**expanded,'decoder_input_ids':sequences[:,:-1],
            'decoder_attention_mask':torch.cat((torch.ones((len(sequences),prefix),device=device,dtype=torch.bool),mask),1)[:,:-1]}
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=current(**inputs,use_cache=False).logits[:,prefix-1:prefix-1+actions.shape[1]]
        return selected_logprobs(logits,actions)
    # Inference reference stays resident in BF16; never move an FP32 copy over PCIe each batch.
    with torch.no_grad():ref_logp=score(reference)
    texts=processor.batch_decode(actions,skip_special_tokens=True);reward_records=[];tasks=[]
    for row,text,m in zip(expanded_rows,texts,mask):
        capped=not bool((actions[len(tasks)]==model.config.eos_token_id).any())
        value,record=transcript_reward(normalize_text(text),row['refs'],row['duration'],capped)
        tasks.append(value);reward_records.append(record)
    if not accumulate:opt.zero_grad(set_to_none=True)
    model.train();freeze_bn(model)
    logp=score(model);old_logp=logp.detach()
    sampling_difference=None
    if verify_sampling:
        sampled=torch.stack([torch.log_softmax(s.float(),-1).gather(1,actions[:,i:i+1]).squeeze(1) for i,s in enumerate(generated.scores)],1)
        sampling_difference=float((sampled-logp.detach())[mask].abs().max())
        if sampling_difference>.15:raise RuntimeError(f'Fast RL policy mismatch: {sampling_difference}')
    del generated
    tasks=torch.tensor(tasks,device=device)
    advantages,returns,kl=advantages_for(tasks,old_logp,ref_logp,mask,groups,baselines,[bucket(r['duration']) for r in expanded_rows])
    loss,stats=sequence_objective(logp,old_logp,mask,advantages)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite critic-free policy loss')
    (loss*loss_scale).backward();del logp,ref_logp,expanded
    anchored=ce(model,batch)
    if not torch.isfinite(anchored):raise RuntimeError('Nonfinite RL teacher-forced loss')
    (anchor*anchored*loss_scale).backward()
    norm=None
    if not accumulate:
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {'loss':float(loss.detach()),'teacher_forced_ce':float(anchored.detach()),'anchor_coefficient':anchor,
        'gradient_norm':float(norm) if norm is not None else None,'samples_per_record':copies,'response_tokens':int(mask.sum()),'max_new_tokens':cap,
        'reward':float(tasks.mean()),'minimum_reward':float(tasks.min()),'train_sample_wer':sum(r['wer'] for r in reward_records)/len(reward_records),
        'train_sample_cer':sum(r['cer'] for r in reward_records)/len(reward_records),'reference_sample_kl':float(kl.mean()),
        'empty_outputs':sum(r['empty'] for r in reward_records),'capped_outputs':sum(r['capped'] for r in reward_records),
        'exact_transcripts':sum(r['exact'] for r in reward_records),'sampling_logprob_max_difference':sampling_difference,
        'optimizer_updates':0 if accumulate else 1,'seconds':time.monotonic()-started,**stats}
