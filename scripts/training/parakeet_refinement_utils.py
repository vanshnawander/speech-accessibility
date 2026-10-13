"""Complete-coverage duration mixing with bounds on the TDT joint lattice."""
from collections import deque
import math
import random
if __package__:
    from .moonshine_refinement_utils import duration_bin
else:
    from moonshine_refinement_utils import duration_bin


def update_plan(rows, seed, max_items=32, padded_seconds=320,
                attention_cost=6000, accumulation=4, joint_cost=8000):
    """Pack shuffled duration bins; mix their remaining microbatches across updates.

    Joint cost estimates B * seconds * (maximum target length + 1). Singleton
    long targets use a chunked joint projection and may exceed this batch bound.
    """
    if not rows or min(max_items, padded_seconds, attention_cost, accumulation, joint_cost) <= 0:
        raise ValueError('Nonempty data and positive limits required')
    rng = random.Random(seed)
    buckets = [[] for _ in range(4)]
    for index, row in enumerate(rows):
        seconds = float(row['duration'])
        if not math.isfinite(seconds) or seconds <= 0 or seconds > padded_seconds or seconds**2 > attention_cost or not row['tokens']:
            raise ValueError(f'Invalid or oversized row: {index}')
        buckets[duration_bin(seconds)].append(index)
    packed = []
    for bucket in buckets:
        rng.shuffle(bucket)
        batches, batch, longest, targets = [], [], 0, 0
        for index in bucket:
            length = max(longest, float(rows[index]['duration']))
            width = max(targets, len(rows[index]['tokens']) + 1)
            n = len(batch) + 1
            if batch and (n > max_items or n*length > padded_seconds or n*length**2 > attention_cost or n*length*width > joint_cost):
                batches.append(batch)
                batch, longest, targets = [], 0, 0
            batch.append(index)
            longest = max(longest, float(rows[index]['duration']))
            targets = max(targets, len(rows[index]['tokens']) + 1)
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
            chosen = rng.choices(active, weights=[len(packed[i]) for i in active], k=1)[0]
            update.append(packed[chosen].popleft())
        updates.append(update)
    return updates


def record_weights(groups, rows):
    """Preserve native TDT mean reduction when unequal microbatches accumulate."""
    counts = [len(group) for group in groups]
    if not counts or min(counts) < 1:
        raise ValueError('Empty microbatch')
    return [n / sum(counts) for n in counts]
