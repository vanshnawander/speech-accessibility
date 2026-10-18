"""Pure data/sampler invariants for the smallest Moonshine experiment."""
from collections import deque
import hashlib
import math
import random

SEED=20261016


def key(value):
    return hashlib.sha256(('sapc2-tiny-v1:'+value).encode()).hexdigest()


def plan_epoch(rows,epoch,policy):
    """Cover every complete recording once, mixing length buckets across updates."""
    if not rows: raise ValueError('Empty training data')
    rng=random.Random(SEED+epoch)
    buckets={}
    for index,row in enumerate(rows):
        seconds=float(row['duration']); width=len(row['tokens'])
        if (not math.isfinite(seconds) or seconds<=0 or seconds>policy['padded_seconds']
                or seconds**2>policy['attention_cost'] or width>policy['decoder_tokens']):
            raise ValueError('Complete recording exceeds policy: '+str(index))
        bucket=next((i for i,b in enumerate((2,3,4,6,8,12,20,35,60,100,200)) if seconds<=b),11)
        buckets.setdefault((row.get('corpus','human'),bucket),[]).append(index)
    queues=[]
    for indices in buckets.values():
        rng.shuffle(indices); batches=[]; batch=[]; longest=0.; width=0
        for index in indices:
            row=rows[index]; count=len(batch)+1
            duration=max(longest,float(row['duration'])); tokens=max(width,len(row['tokens']))
            if batch and (count>policy['max_items'] or count*duration>policy['padded_seconds']
                    or count*duration**2>policy['attention_cost'] or count*tokens>policy['decoder_tokens']):
                batches.append(batch); batch=[]; longest=0.; width=0
            batch.append(index); longest=max(longest,float(row['duration'])); width=max(width,len(row['tokens']))
        if batch: batches.append(batch)
        rng.shuffle(batches); queues.append(deque(batches))
    result=[]
    while any(queues):
        update=[]
        for _ in range(policy['accumulation']):
            active=[q for q in queues if q]
            if not active: break
            selected=rng.choices(active,weights=[len(q) for q in active],k=1)[0]
            update.append(selected.popleft())
        result.append(update)
    return result


def distillation_target(teacher_text,seconds,capped=False):
    """Reject empty, capped or implausibly repetitive pseudo labels; never use Dev."""
    words=teacher_text.split()
    if capped or not words or len(words)>max(15,seconds*6): return None
    if len(words)>12 and len(set(words))/len(words)<.12: return None
    return ' '.join(words)
