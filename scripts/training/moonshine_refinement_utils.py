"""Deterministic, complete-coverage mixed-duration update planning for Moonshine."""
from collections import deque
import math
import random


def duration_bin(seconds):
    """Assign broad ranges so a microbatch has varied lengths without extreme padding."""
    return 0 if seconds <= 3 else 1 if seconds <= 8 else 2 if seconds <= 20 else 3


def update_plan(rows, seed, max_items=96, padded_seconds=768, attention_cost=9000, accumulation=4):
    """Visit each row once; randomly mix duration ranges within effective updates.

    Microbatches shuffle within broad duration ranges. Gradient accumulation
    mixes ranges while avoiding padding every short recording to 60 seconds.
    All bounds apply to the longest recording, including singleton batches.
    """
    if not rows or min(max_items, padded_seconds, attention_cost, accumulation) <= 0:
        raise ValueError('Nonempty data and positive batch limits required')
    rng = random.Random(seed)
    buckets = [[] for _ in range(4)]
    for index, row in enumerate(rows):
        seconds = float(row['duration'])
        if not math.isfinite(seconds) or seconds <= 0 or seconds > padded_seconds or seconds ** 2 > attention_cost:
            raise ValueError(f'Record cannot fit batch limits: {index}, {seconds}')
        buckets[duration_bin(seconds)].append(index)
    packed = []
    for bucket in buckets:
        rng.shuffle(bucket)
        batches, batch, longest = [], [], 0
        for index in bucket:
            new_max = max(longest, float(rows[index]['duration']))
            n = len(batch) + 1
            if batch and (n > max_items or n * new_max > padded_seconds or n * new_max ** 2 > attention_cost):
                batches.append(batch)
                batch, longest = [], 0
            batch.append(index)
            longest = max(longest, float(rows[index]['duration']))
        if batch:
            batches.append(batch)
        rng.shuffle(batches)
        packed.append(deque(batches))
    updates = []
    while any(packed):
        update = []
        for _ in range(accumulation):
            active = [i for i, queue in enumerate(packed) if queue]
            if not active:
                break
            # Sample remaining microbatches uniformly. Forcing every active range
            # into each update exhausts rare/short ranges early and produces an
            # unintended long-audio curriculum at the end of every epoch.
            chosen = rng.choices(active, weights=[len(packed[i]) for i in active], k=1)[0]
            update.append(list(packed[chosen].popleft()))
        updates.append(update)
    return updates


def learning_rate(step, total, peak=1e-5, warmup=100, floor=0.05):
    """Warm up then cosine-decay, with an explicit minimum learning-rate fraction."""
    if step < 1 or total < 1 or not 0 < floor <= 1:
        raise ValueError('Invalid schedule')
    warmup = min(warmup, max(1, total // 10))
    if step <= warmup:
        return peak * step / warmup
    fraction = min(1, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2)


def token_weights(groups, rows):
    """Weight microbatch mean losses by valid targets, including EOS, excluding padding."""
    counts = [sum(len(rows[i]['tokens']) for i in batch) for batch in groups]
    if not counts or min(counts) <= 0:
        raise ValueError('Every microbatch needs nonempty targets')
    return [count / sum(counts) for count in counts]
