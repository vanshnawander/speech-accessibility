"""Manifests, audio loading, Moonshine batches, and the training sampler.

A manifest row (one recording, built by prepare_data.py) looks like:
    {"id": "...", "speaker": "...", "etiology": "...",
     "audio_filepath": "train/<speaker>/<file>.wav",   # relative to the SAPC folder
     "samples": 57760, "duration": 3.61,
     "text": raw transcript, "target": training text, "refs": [ref1, ref2]}
"""
from array import array
from collections import Counter, deque
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import wave

import numpy as np

SAPC_DIR = Path(__file__).resolve().parents[1]

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 20 * SAMPLE_RATE  # Moonshine Tiny decodes long audio in 20 s windows
MIN_SAMPLES = 1280                 # shorter inputs are zero-padded (encoder minimum)

# Moonshine special tokens: the decoder starts from BOS; EOS and PAD share one ID.
BOS_ID = 1
EOS_ID = PAD_ID = 2


# ---------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------

def resolve(path):
    """Paths in configs/manifests are relative to the SAPC folder."""
    path = Path(path)
    return path if path.is_absolute() else SAPC_DIR / path


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    """Write via a temporary file so a crash never leaves half a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.next')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def read_audio(row):
    """Load a 16 kHz mono PCM16 WAV as float32 in [-1, 1].

    If the row has 'offset_samples' / 'sample_count', only that slice is read
    (used for 20 s decoding windows). A 'speed' factor other than 1 resamples the waveform
    (speed perturbation: 1.1 plays 10% faster and higher, as in Kaldi's augmentation).
    """
    with wave.open(str(resolve(row['audio_filepath'])), 'rb') as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise RuntimeError('Expected 16 kHz mono PCM16: ' + row['id'])
        start = int(row.get('offset_samples', 0))
        count = int(row.get('sample_count', stream.getnframes() - start))
        stream.setpos(start)
        pcm = stream.readframes(count)
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if len(audio) != count:
        raise RuntimeError('Truncated audio: ' + row['id'])
    speed = float(row.get('speed', 1.0))
    if speed != 1.0:
        positions = np.arange(int(round(len(audio) / speed))) * speed
        audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def decoding_windows(row, window_samples=WINDOW_SAMPLES):
    """Split a recording into consecutive windows (the last one may be shorter).

    Default 20 s. Training sees whole recordings (up to 180 s), so a larger window avoids
    cutting words at window boundaries; see evaluate.py --window-seconds.
    """
    total = int(row['samples'])
    windows = []
    for start in range(0, total, window_samples):
        count = min(window_samples, total - start)
        windows.append({**row, 'offset_samples': start, 'sample_count': count,
                        'duration': count / SAMPLE_RATE})
    return windows


# ---------------------------------------------------------------------------
# Model inputs
# ---------------------------------------------------------------------------

def load_processor(checkpoint_dir):
    """Load the HF processor and pin its special tokens to the IDs in config.json.

    The upstream Moonshine repository ships without tokenizer_config.json, so the
    tokenizer's BOS/EOS/PAD are set explicitly before any training labels are built.
    """
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(checkpoint_dir), local_files_only=True)
    config = json.loads((Path(checkpoint_dir) / 'config.json').read_text())
    for name in ('bos', 'eos', 'pad'):
        token_id = config[name + '_token_id']
        setattr(processor.tokenizer, name + '_token', processor.tokenizer.convert_ids_to_tokens(token_id))
        if getattr(processor.tokenizer, name + '_token_id') != token_id:
            raise RuntimeError(f'{name} token ID mismatch')
    return processor


def add_target_tokens(rows, tokenizer, chunk=20000):
    """Store each row's training target as token IDs: text tokens + EOS (no BOS).

    IDs are kept as compact 16-bit arrays (2 bytes per token instead of ~36 for a Python
    int in a list) and tokenized in chunks; this saves over a gigabyte of RAM on Train.
    """
    code = 'H' if len(tokenizer) <= 65536 else 'I'  # 16-bit IDs when the vocabulary allows, else 32-bit
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        all_ids = tokenizer([row['target'] for row in part], add_special_tokens=False)['input_ids']
        for row, ids in zip(part, all_ids):
            if not ids:
                raise RuntimeError('Empty target: ' + row['id'])
            row['tokens'] = array(code, ids + [tokenizer.eos_token_id])
    return rows


def keep_training_fields(rows):
    """Drop manifest fields that training never reads, to save RAM."""
    needed = ('id', 'audio_filepath', 'duration', 'tokens', 'refs', 'etiology')
    return [{key: row[key] for key in needed if key in row} for row in rows]


def make_batch(processor, rows, audio_readers):
    """Build one teacher-forcing batch on CPU.

    For a target "a b <eos>":
        decoder_input_ids = <bos> a b      (what the decoder sees)
        labels            = a b <eos>      (what it must predict at each position)
    Shorter targets are padded: labels with -100 (ignored by the loss), decoder
    inputs with PAD and a 0 in decoder_attention_mask. Because PAD == EOS in
    Moonshine, padding is identified by length, never by token ID.
    """
    import torch

    audio = list(audio_readers.map(read_audio, rows))
    audio = [np.pad(a, (0, max(0, MIN_SAMPLES - len(a)))) for a in audio]
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, padding=True,
                       return_attention_mask=True, return_tensors='pt')

    width = max(len(row['tokens']) for row in rows)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, row in enumerate(rows):
        labels[i, :len(row['tokens'])] = torch.tensor(list(row['tokens']), dtype=torch.long)

    decoder_input_ids = torch.full_like(labels, PAD_ID)
    decoder_input_ids[:, 0] = BOS_ID
    decoder_attention_mask = torch.ones_like(decoder_input_ids)
    if width > 1:
        previous_labels = labels[:, :-1]  # shift right by one
        decoder_input_ids[:, 1:] = previous_labels.masked_fill(previous_labels == -100, PAD_ID)
        decoder_attention_mask[:, 1:] = (previous_labels != -100).long()

    # The audio attention mask has one 0/1 entry per sample. As int64 it is twice the size
    # of the audio itself; store it as uint8 while queued on the CPU. to_model_device()
    # restores int64, so the model sees exactly the same input.
    inputs['attention_mask'] = inputs['attention_mask'].to(torch.uint8)
    return {**inputs, 'decoder_input_ids': decoder_input_ids,
            'decoder_attention_mask': decoder_attention_mask, 'labels': labels}


def to_model_device(cpu_batch, device):
    """Move a make_batch() batch to the model's device, restoring int64 masks."""
    import torch
    batch = {}
    for key, value in cpu_batch.items():
        if value.dtype == torch.uint8:
            value = value.long()
        batch[key] = value.to(device, non_blocking=True)
    return batch


# ---------------------------------------------------------------------------
# Dev subsets
# ---------------------------------------------------------------------------

def load_dev_rows(manifest, limit=0):
    """All of Dev, or a fixed subset of `limit` recordings.

    The subset is "first N ids by SHA-256 of the id", the same rule the earlier Modal
    runs used, so a local Dev-1000 score is comparable with the historical ones.
    """
    rows = read_jsonl(manifest)
    if limit:
        rows = sorted(rows, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:limit]
        rows.sort(key=lambda row: row['id'])
    return rows


# ---------------------------------------------------------------------------
# Training sampler
# ---------------------------------------------------------------------------

# Duration buckets (seconds) for balanced sampling.
BALANCE_UPPER_EDGES = (2, 3, 5, 8, 12, 20, 35, math.inf)
BALANCE_LABELS = ('<=2', '2-3', '3-5', '5-8', '8-12', '12-20', '20-35', '>35')


def balance_bucket(seconds):
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid duration')
    return next(i for i, edge in enumerate(BALANCE_UPPER_EDGES) if seconds <= edge)


def balance_by_duration(rows, seed, max_repeats=None):
    """Resample so that every duration bucket contributes the same number of rows.

    The largest bucket sets the count. Smaller buckets (very short and very long
    recordings) are repeated in shuffled cycles, so every recording appears at
    least once per epoch and repeat counts within a bucket differ by at most one.

    max_repeats caps the boost: a bucket gets at most max_repeats x its own size. Full
    balancing repeats the ~6.6k recordings over 35 s 15-16 times per epoch, which is
    46% of all audio processed; a cap of 2 keeps the boost for rare lengths while
    making an epoch about 3x cheaper.
    Returns (rows for one epoch, summary).
    """
    buckets = [[] for _ in BALANCE_LABELS]
    for index, row in enumerate(rows):
        buckets[balance_bucket(row['duration'])].append(index)
    if any(not bucket for bucket in buckets):
        raise ValueError('Every duration bucket needs at least one recording')

    per_bucket = max(len(bucket) for bucket in buckets)
    rng = random.Random(seed)
    chosen_indices = []
    summary = []
    for label, bucket in zip(BALANCE_LABELS, buckets):
        draws = per_bucket if max_repeats is None else min(per_bucket, max_repeats * len(bucket))
        chosen = []
        while len(chosen) < draws:
            cycle = bucket.copy()
            rng.shuffle(cycle)
            chosen.extend(cycle[:draws - len(chosen)])
        repeats = Counter(chosen)
        chosen_indices.extend(chosen)
        summary.append({
            'bucket': label, 'recordings': len(bucket), 'draws': draws,
            'min_repeats': min(repeats.values()), 'max_repeats': max(repeats.values()),
            'hours': sum(float(rows[i]['duration']) for i in bucket) / 3600,
            'drawn_hours': sum(float(rows[i]['duration']) for i in chosen) / 3600,
        })
    return [rows[i] for i in chosen_indices], {'recordings': len(rows),
                                               'draws_per_epoch': len(chosen_indices),
                                               'buckets': summary}


def oversample_by_etiology(rows, seed, factors, speed_range=None):
    """Add extra presentations of the etiologies that the model finds hardest.

    rows is one epoch (already duration-balanced). For each etiology with factor f > 1, the epoch
    gains round((f - 1) x its rows) extra draws, taken in shuffled cycles of that etiology's rows,
    so nothing is dropped and the duration mix of the extras follows the balanced epoch's.
    The factors come from the starting model's Dev WER per etiology relative to its overall WER
    (e.g. cerebral palsy 1.56, Down syndrome 1.37 for Tiny). With speed_range (lo, hi), each
    extra draw is played at a speed drawn uniformly from that range (and its duration adjusted),
    so the repeated recordings are not exact copies. Returns (rows, summary).
    """
    by_etiology = {}
    for row in rows:
        by_etiology.setdefault(row.get('etiology', 'unknown'), []).append(row)
    rng = random.Random(seed + 1)
    extras, summary = [], []
    for etiology, factor in sorted(factors.items()):
        group = by_etiology.get(etiology, [])
        draws = int(round(max(0.0, factor - 1) * len(group)))
        chosen = []
        while group and len(chosen) < draws:
            cycle = group.copy()
            rng.shuffle(cycle)
            chosen.extend(cycle[:draws - len(chosen)])
        for row in chosen:
            speed = rng.uniform(*speed_range) if speed_range else 1.0
            extras.append({**row, 'speed': round(speed, 4), 'duration': float(row['duration']) / speed})
        summary.append({'etiology': etiology, 'factor': factor, 'rows_in_epoch': len(group), 'extra_draws': draws,
                        'extra_hours': sum(float(r['duration']) for r in extras[-draws:] if draws) / 3600})
    return rows + extras, {'extra_draws': len(extras), 'speed_range': speed_range, 'etiologies': summary}


# Finer duration groups (seconds) used only to keep each microbatch similar in length,
# so little compute is wasted on padding.
BATCH_GROUP_UPPER_EDGES = (2, 3, 4, 6, 8, 12, 20, 35, 60, 100, 200)


def fits(count, longest_seconds, widest_tokens, policy):
    """Would a microbatch of `count` rows padded to these sizes stay within the policy?

    policy keys:
      max_items       rows per microbatch
      padded_seconds  rows x longest audio (audio memory)
      attention_cost  rows x longest audio^2 (encoder attention memory) for padded microbatches;
                      a row on its own always fits, because without padding the attention
                      kernel never materializes the (frames x frames) matrices
      decoder_tokens  rows x longest target (decoder memory)
    """
    return (count <= policy['max_items']
            and count * longest_seconds <= policy['padded_seconds']
            and (count == 1 or count * longest_seconds ** 2 <= policy['attention_cost'])
            and count * widest_tokens <= policy['decoder_tokens'])


def plan_epoch(rows, seed, policy):
    """Plan one epoch as a list of optimizer updates.

    Each update is a list of `policy['accumulation']` microbatches, and each microbatch
    is a list of row indices of similar duration. Microbatches from different duration
    groups are interleaved at random, so each update sees a mix of lengths.
    Every row is used exactly once.
    """
    if not rows:
        raise ValueError('Empty training data')
    rng = random.Random(seed)

    groups = {}
    for index, row in enumerate(rows):
        seconds = float(row['duration'])
        if not math.isfinite(seconds) or seconds <= 0 or not fits(1, seconds, len(row['tokens']), policy):
            raise ValueError('Recording does not fit the batch policy on its own: ' + row['id'])
        group = next((i for i, edge in enumerate(BATCH_GROUP_UPPER_EDGES) if seconds <= edge),
                     len(BATCH_GROUP_UPPER_EDGES))
        groups.setdefault(group, []).append(index)

    # Pack each duration group greedily into microbatches.
    queues = []
    for _, indices in sorted(groups.items()):
        rng.shuffle(indices)
        microbatches = []
        current, longest, widest = [], 0.0, 0
        for index in indices:
            seconds = float(rows[index]['duration'])
            tokens = len(rows[index]['tokens'])
            if current and not fits(len(current) + 1, max(longest, seconds), max(widest, tokens), policy):
                microbatches.append(current)
                current, longest, widest = [], 0.0, 0
            current.append(index)
            longest = max(longest, seconds)
            widest = max(widest, tokens)
        if current:
            microbatches.append(current)
        rng.shuffle(microbatches)
        queues.append(deque(microbatches))

    # Draw microbatches from groups in proportion to how many each has left.
    updates = []
    while any(queues):
        update = []
        for _ in range(policy['accumulation']):
            remaining = [queue for queue in queues if queue]
            if not remaining:
                break
            queue = rng.choices(remaining, weights=[len(q) for q in remaining], k=1)[0]
            update.append(queue.popleft())
        updates.append(update)
    return updates
