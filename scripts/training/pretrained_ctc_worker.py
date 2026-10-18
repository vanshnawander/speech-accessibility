"""Budgeted adaptation of a pretrained causal/cache-aware Conformer CTC encoder."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from compact_ctc import TextCodec
from compact_ctc_worker import GPUUtilization, minimum_frames, read_rows, sha, write_json
from moonshine_refinement_utils import learning_rate

ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/pretrained_medium')
SEED = 20261016
FEATURE_CACHE = None


def update_plan(rows, seed, max_items=96, padded_seconds=768, attention_cost=80000, accumulation=1):
    """Bound length ratios as in Indra's width batches, then shuffle batch order.

    Bounds use the complete recording. Every ID occurs exactly once, and the
    seeded global shuffle avoids a short-to-long training curriculum.
    """
    if accumulation != 1 or not rows or min(max_items, padded_seconds, attention_cost) <= 0:
        raise ValueError('Expected nonempty rows, positive limits and accumulation=1')
    for row in rows:
        length = float(row['duration'])
        if not math.isfinite(length) or length <= 0 or length > padded_seconds or length**2 > attention_cost:
            raise ValueError('Complete recording exceeds batch bounds')
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    indices.sort(key=lambda i: rows[i]['duration'])
    batches, batch = [], []
    # Vary the first boundary between epochs without changing coverage.
    first_limit = rng.randint(max(1, max_items//2), max_items)
    for index in indices:
        longest = float(rows[index]['duration'])
        n = len(batch)+1
        limit = first_limit if not batches else max_items
        if batch and (n > limit or n*longest > padded_seconds or n*longest**2 > attention_cost
                      or longest > 1.3*max(2., float(rows[batch[0]]['duration']))):
            batches.append(batch); batch = []
        batch.append(index)
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return [[batch] for batch in batches]


def read_audio(row):
    # Match the verified teacher/Track 2 PCM reader. libsndfile stalled on a
    # mounted WAV that wave.readframes read immediately with identical samples.
    import wave
    with wave.open(row['audio_filepath'], 'rb') as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError('Expected 16 kHz mono PCM16 WAV')
        frames = stream.getnframes()
        pcm = stream.readframes(frames)
    audio = np.frombuffer(pcm, dtype='<i2')
    if not len(audio) or len(audio) != frames:
        raise ValueError('Empty or truncated WAV')
    if abs(len(audio) / 16000 - float(row['duration'])) > .025:
        raise ValueError('Audio duration differs from manifest')
    return torch.from_numpy(audio.astype(np.float32) / 32768.)


def load(path=None, training=False):
    from nemo.collections.asr.models import EncDecCTCModelBPE
    from omegaconf import open_dict
    base = ROOT / 'base_ctc.nemo'
    config = EncDecCTCModelBPE.restore_from(str(base), return_config=True)
    with open_dict(config):
        config.encoder.att_context_size = [[70, 0], [70, 1]]
        config.encoder.att_context_probs = [.5, .5]
        config.encoder.use_pytorch_sdpa = True
    model = EncDecCTCModelBPE.restore_from(str(base), map_location=torch.device('cpu'),
                                          override_config_path=config)
    if path:
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
    model.preprocessor.featurizer.dither = 0.
    model.preprocessor.featurizer.pad_to = 0
    model.encoder.set_default_att_context_size([70, 0])
    return model.train() if training else model.eval()


def prepare():
    model = load()
    folder = ROOT / 'data'
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT.parent / 'data_s2'
    identity = {'source_audit_sha256': sha(source / 'audit.json'),
                'base_sha256': sha(ROOT / 'base_ctc.nemo'), 'tokenizer': 'original 1024-piece SentencePiece',
                'context_training': [[70, 0], [70, 1]], 'frontend': 'original unnormalized 80-mel'}
    marker = folder / 'audit.json'
    if marker.exists():
        report = json.loads(marker.read_text())
        if report['identity'] != identity:
            raise ValueError('Pretrained data identity changed')
        return report
    unk = model.tokenizer.tokenizer.unk_id()
    splits = {}
    for split in ('train', 'validation'):
        kept, rejected = [], {}
        for row in read_rows(source / (split + '.jsonl')):
            tokens = model.tokenizer.text_to_ids(row['text'])
            frames = math.floor(float(row['duration']) * 100) // 8
            reason = 'empty' if not tokens else 'unknown' if unk in tokens else 'ctc_unalignable' if minimum_frames(tokens) > frames else None
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            kept.append({**row, 'tokens': tokens})
        if not kept:
            raise ValueError('Empty pretrained split')
        path = folder / (split + '.jsonl')
        with path.open('w') as stream:
            for row in kept:
                stream.write(json.dumps(row) + '\n')
        splits[split] = {'records': len(kept), 'hours': sum(r['duration'] for r in kept) / 3600,
                         'speakers': len({r['speaker'] for r in kept}), 'excluded': rejected, 'sha256': sha(path)}
    report = {'identity': identity, 'splits': splits, 'train_dev_speaker_overlap': 0,
              'note': 'Conservative 80ms CTC feasibility check, no waveform or transcript truncation'}
    write_json(marker, report)
    return report


def prepare_teacher_targets():
    import editdistance
    model = load()
    folder = ROOT / 'data'
    rows = read_rows(folder / 'train.jsonl')
    path = folder / 'teacher/predictions.jsonl'
    progress = json.loads((folder / 'teacher/progress.json').read_text())
    if sha(path) != progress['prediction_sha256']:
        raise ValueError('Teacher prediction hash differs')
    predictions = {r['id']: r for r in read_rows(path)}
    if set(predictions) - {r['id'] for r in rows}:
        raise ValueError('Foreign teacher recordings')
    counts, accepted = {}, 0
    unk = model.tokenizer.tokenizer.unk_id()
    output = folder / 'teacher/targets.jsonl'
    with output.open('w') as stream:
        for row in rows:
            prediction = predictions.get(row['id'])
            reason, target = None, None
            if prediction is None:
                reason = 'not_decoded_within_teacher_budget'
            elif prediction['generation_capped']:
                reason = 'generation_capped'
            else:
                text = TextCodec.normalize(prediction['text'])
                if not text:
                    reason = 'empty'
                elif editdistance.eval(row['text'], text) / max(1, len(row['text'])) > .3:
                    reason = 'disagreement'
                else:
                    target = model.tokenizer.text_to_ids(text)
                    if unk in target or minimum_frames(target) > math.floor(row['duration'] * 100) // 8:
                        target, reason = None, 'unknown_or_unalignable'
            if reason:
                counts[reason] = counts.get(reason, 0) + 1
            if target:
                accepted += 1
            stream.write(json.dumps({'id': row['id'], 'tokens': target}) + '\n')
    report = {'source_prediction_sha256': sha(path), 'targets_sha256': sha(output),
              'train_sha256': sha(folder / 'train.jsonl'), 'accepted': accepted,
              'recordings': len(rows), 'teacher_decoded': len(predictions), 'rejected': counts,
              'gate': 'CER<=.3, not capped, nonempty, known tokenizer pieces, CTC feasible',
              'human_labels': 'retained for every training recording'}
    write_json(folder / 'teacher/targets_report.json', report)
    return report


def load_wave_batch(rows):
    if FEATURE_CACHE is not None:
        values = [FEATURE_CACHE[r['id']].transpose(0, 1) for r in rows]
        lengths = torch.tensor([len(v) for v in values])
        return torch.nn.utils.rnn.pad_sequence(values, batch_first=True).transpose(1, 2).contiguous().pin_memory(), lengths
    with ThreadPoolExecutor(8) as readers:
        audio = list(readers.map(read_audio, rows))
    lengths = torch.tensor([len(w) for w in audio])
    values = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).pin_memory()
    return values, lengths


def loss_ctc(log_probs, lengths, targets, blank):
    for length, target in zip(lengths.tolist(), targets):
        if not target or minimum_frames(target) > length:
            raise ValueError('CTC label cannot align to the complete recording')
    flat = torch.tensor([t for row in targets for t in row], device=log_probs.device, dtype=torch.long)
    sizes = torch.tensor([len(row) for row in targets], dtype=torch.long)
    return F.ctc_loss(log_probs.float().log_softmax(-1).transpose(0, 1), flat,
                      lengths.cpu(), sizes, blank=blank, reduction='mean', zero_infinity=False)


def forward(model, wave, lengths):
    with torch.no_grad():
        if wave.ndim == 3:
            features, feature_lengths = wave.cuda(non_blocking=True).float(), lengths.cuda()
        else:
            features, feature_lengths = model.preprocessor(input_signal=wave.cuda(non_blocking=True), length=lengths.cuda())
    with torch.autocast('cuda', dtype=torch.bfloat16):
        log_probs, output_lengths, _ = model(processed_signal=features, processed_signal_length=feature_lengths)
    return log_probs, output_lengths


def quick_dev(model, rows, context):
    import editdistance
    from normalize_hyp import normalize_text
    model.eval()
    model.encoder.set_default_att_context_size([70, context])
    blank = model.decoder.num_classes_with_blank - 1
    errors = {'word': 0, 'char': 0}
    denominator = {'word': 0, 'char': 0}
    empty = 0
    with torch.inference_mode():
        for row in rows:
            # Dev remains raw audio and never enters the training feature cache.
            wave = read_audio(row)[None].pin_memory()
            lengths = torch.tensor([wave.shape[-1]])
            log_probs, lengths = forward(model, wave, lengths)
            previous, ids = blank, []
            for token in log_probs[0, :int(lengths[0])].argmax(-1).tolist():
                if token != blank and token != previous:
                    ids.append(token)
                previous = token
            text = normalize_text(model.tokenizer.ids_to_text(ids))
            empty += not text.strip()
            references = [row['norm_text_with_disfluency'], row['norm_text_without_disfluency']]
            for kind in ('word', 'char'):
                hypothesis = text.split() if kind == 'word' else list(text)
                candidates = []
                for ref in references:
                    ref = ref.split() if kind == 'word' else list(ref)
                    if ref:
                        candidates.append((min(editdistance.eval(ref, hypothesis), len(ref)), len(ref)))
                err, count = min(candidates, key=lambda pair: pair[0] / pair[1])
                errors[kind] += err; denominator[kind] += count
    model.train()
    return {'wer': errors['word'] / denominator['word'], 'cer': errors['char'] / denominator['char'],
            'records': len(rows), 'empty': empty, 'context': [70, context],
            'scoring': 'Quick normalized dual-reference clipped edit distance; final official CPU SCTK required'}


def cache_features(commit=lambda: None):
    """CPU-only deterministic frontend staging; no GPU pays for tiny-file reads."""
    model = load()
    # NeMo restores its own thread setting during import/model construction.
    torch.set_num_threads(1)
    preprocessor = model.preprocessor.eval()
    del model
    rows = sorted(read_rows(ROOT / 'data/train.jsonl'), key=lambda r: (r['duration'], r['id']))
    folder = ROOT / 'features_batched'
    folder.mkdir(exist_ok=True)
    identity = {'train_sha256': sha(ROOT / 'data/train.jsonl'), 'base_sha256': sha(ROOT / 'base_ctc.nemo'),
                'dtype': 'float16', 'frontend': 'pretrained CPU frontend in duration-sorted batches, dither=0; SpecAugment remains online'}
    if (folder / 'complete.json').exists():
        report = json.loads((folder / 'complete.json').read_text())
        if report['identity'] != identity:
            raise ValueError('Feature cache identity changed')
        return report
    shards, total_bytes = [], 0
    started = time.monotonic()
    with ThreadPoolExecutor(32) as readers, ThreadPoolExecutor(1) as prefetch:
        def load_batch(batch):
            waves = list(readers.map(read_audio, batch))
            return torch.nn.utils.rnn.pad_sequence(waves, batch_first=True), torch.tensor([len(w) for w in waves])
        for start in range(0, len(rows), 1024):
            path = folder / f'shard_{start // 1024:04d}.pt'
            batch = rows[start:start+1024]
            if not path.exists():
                groups, group = [], []
                for row in batch:
                    if group and (len(group) >= 64 or (len(group)+1) * row['duration'] > 512):
                        groups.append(group); group = []
                    group.append(row)
                if group:
                    groups.append(group)
                values = {}
                future = prefetch.submit(load_batch, groups[0])
                for index, group in enumerate(groups):
                    waves, lengths = future.result()
                    if index + 1 < len(groups):
                        future = prefetch.submit(load_batch, groups[index+1])
                    with torch.inference_mode():
                        features, frame_lengths = preprocessor(input_signal=waves, length=lengths)
                    for i, row in enumerate(group):
                        values[row['id']] = features[i, :, :int(frame_lengths[i])].half().contiguous()
                torch.save(values, path.with_suffix('.next'))
                path.with_suffix('.next').replace(path)
            else:
                values = torch.load(path, map_location='cpu', weights_only=True)
            if set(values) != {r['id'] for r in batch}:
                raise ValueError('Feature shard IDs differ')
            size = sum(v.numel() * v.element_size() for v in values.values())
            total_bytes += size
            shards.append({'path': path.name, 'sha256': sha(path), 'records': len(values), 'tensor_bytes': size})
            if len(shards) % 4 == 0:
                report = {'records': min(start+1024, len(rows)), 'required': len(rows), 'seconds': time.monotonic()-started}
                print(json.dumps(report), flush=True)
                write_json(folder / 'progress.json', report); commit()
            del values
    report = {'identity': identity, 'shards': shards, 'records': len(rows), 'tensor_bytes': total_bytes,
              'seconds': time.monotonic()-started}
    write_json(folder / 'complete.json', report); commit()
    return report


def load_feature_cache():
    global FEATURE_CACHE
    folder = ROOT / 'features_batched'
    report = json.loads((folder / 'complete.json').read_text())
    if report['identity']['train_sha256'] != sha(ROOT / 'data/train.jsonl'):
        raise ValueError('Feature cache manifest mismatch')
    import hashlib
    import io
    from collections import deque
    FEATURE_CACHE = {}
    started = time.monotonic()
    def read_shard(shard):
        # A single sequential mounted-file read avoids thousands of ZIP seeks.
        data = (folder / shard['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != shard['sha256']:
            raise ValueError('Feature shard checksum mismatch')
        return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    with ThreadPoolExecutor(4) as readers:
        shards = iter(report['shards'])
        pending = deque(readers.submit(read_shard, shard) for _, shard in zip(range(4), shards))
        index = 0
        while pending:
            values = pending.popleft().result()
            FEATURE_CACHE.update(values)
            index += 1
            shard = next(shards, None)
            if shard is not None:
                pending.append(readers.submit(read_shard, shard))
            if index % 32 == 0:
                print(json.dumps({'loaded_feature_shards':index,'records':len(FEATURE_CACHE),
                                  'cache_load_seconds':time.monotonic()-started}),flush=True)
    if len(FEATURE_CACHE) != report['records']:
        raise ValueError('Incomplete feature cache')


def benchmark(commit=lambda: None):
    """Choose useful audio throughput from sustained, real CTC backward passes."""
    import hashlib
    import gc
    load_feature_cache()
    rows = sorted(read_rows(ROOT / 'data/train.jsonl'), key=lambda r: hashlib.sha256(r['id'].encode()).digest())[:8192]
    targets = {r['id']: r['tokens'] for r in read_rows(ROOT / 'data/teacher/targets.jsonl')}
    model = load(training=True).cuda()
    torch.set_num_threads(2)
    blank = model.decoder.num_classes_with_blank - 1
    results = []
    for items, padded, attention in ((96, 768, 80000), (192, 1536, 160000), (384, 3072, 240000)):
        policy = {'max_items': items, 'padded_seconds': padded, 'attention_cost': attention, 'accumulation': 1}
        plan = update_plan(rows, SEED, **policy)
        audio_seconds, compute_seconds, teacher_records, data_wait = 0., 0., 0, 0.
        measured_started = None
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        try:
            with ThreadPoolExecutor(1) as prefetch, GPUUtilization() as utilization:
                index = 0
                future = prefetch.submit(load_wave_batch, [rows[i] for i in plan[0][0]])
                while True:
                    batch = [rows[i] for i in plan[index % len(plan)][0]]
                    waited = time.monotonic()
                    wave, lengths = future.result()
                    data_wait += time.monotonic() - waited
                    future = prefetch.submit(load_wave_batch, [rows[i] for i in plan[(index + 1) % len(plan)][0]])
                    model.zero_grad(set_to_none=True)
                    start = time.monotonic()
                    logits, output_lengths = forward(model, wave, lengths)
                    loss = loss_ctc(logits, output_lengths, [r['tokens'] for r in batch], blank)
                    selected = [i for i, r in enumerate(batch) if targets.get(r['id'])]
                    if selected:
                        loss = loss + .2 * len(selected) / len(batch) * loss_ctc(logits[selected], output_lengths[selected],
                                            [targets[batch[i]['id']] for i in selected], blank)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    torch.cuda.synchronize()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Benchmark CTC loss is nonfinite')
                    if index >= 2:
                        if measured_started is None:
                            measured_started = start
                        audio_seconds += sum(r['duration'] for r in batch)
                        compute_seconds += time.monotonic() - start
                    teacher_records += len(selected)
                    index += 1
                    # Long enough for NVML steady-state samples; never select on a kernel peak.
                    if measured_started is not None and time.monotonic() - measured_started >= 25:
                        break
                result = {'policy': policy, 'audio_seconds_per_compute_second': audio_seconds / compute_seconds,
                          'audio_seconds_per_wall_second': audio_seconds / (time.monotonic() - measured_started),
                          'wall_seconds': time.monotonic() - started, 'measured_steps': index - 2,
                          'teacher_targets_used': teacher_records, 'data_wait_seconds': data_wait,
                          'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9, **utilization.summary()}
            results.append(result)
        except torch.cuda.OutOfMemoryError:
            results.append({'policy': policy, 'out_of_memory': True})
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect(); torch.cuda.empty_cache()
        print(json.dumps(results[-1]), flush=True)
    valid = [r for r in results if not r.get('out_of_memory') and r['gpu_utilization_recent_mean_percent'] >= 60]
    result = {'candidates': results, 'selected': max(valid, key=lambda r: r['audio_seconds_per_wall_second'])['policy'] if valid else None,
              'minimum_sustained_utilization_percent': 60,
              'feature_cache_sha256': sha(ROOT / 'features_batched/complete.json')}
    write_json(ROOT / 'gpu_benchmark.json', result); commit()
    if not valid:
        raise RuntimeError('Sustained GPU utilization below 60%; full training refused until the bottleneck is resolved')
    return result


def fit(commit=lambda: None, seconds=16200, smoke=False):
    import glm_asr_nano_dev_worker as official
    folder = ROOT / ('smoke' if smoke else 'training')
    folder.mkdir(parents=True, exist_ok=True)
    data = ROOT / 'data'
    audit = json.loads((data / 'audit.json').read_text())
    for split in ('train', 'validation'):
        if sha(data / (split + '.jsonl')) != audit['splits'][split]['sha256']:
            raise ValueError('Audited pretrained data changed')
    rows = read_rows(data / 'train.jsonl')
    if smoke:
        rows = sorted(rows, key=lambda r: (r['duration'], r['id']))
        rows = [*rows[:8], rows[-1]]
    report_path = data / 'teacher/targets_report.json'
    targets = {}
    if report_path.exists():
        report = json.loads(report_path.read_text())
        target_path = data / 'teacher/targets.jsonl'
        if sha(target_path) != report['targets_sha256'] or sha(data / 'train.jsonl') != report['train_sha256']:
            raise ValueError('Teacher target provenance differs')
        targets = {r['id']: r['tokens'] for r in read_rows(target_path)}
    elif not smoke:
        raise ValueError('Prepare Cohere supervision before training')
    policy = {'max_items': 32, 'padded_seconds': 256, 'attention_cost': 40000, 'accumulation': 1}
    if not smoke:
        policy = json.loads((ROOT / 'gpu_benchmark.json').read_text())['selected']
        load_feature_cache()
    epochs = 8
    plans = [update_plan(rows, SEED + epoch, **policy) for epoch in range(epochs)]
    max_updates = 4 if smoke else sum(map(len, plans))
    identity = {'data_audit_sha256': sha(data / 'audit.json'), 'base_sha256': sha(ROOT / 'base_ctc.nemo'),
                'teacher_report_sha256': sha(report_path) if targets else None, 'worker_sha256': sha(__file__),
                'policy': policy, 'epochs': epochs, 'peak_lr': 2e-4, 'warmup': 300,
                'batching': 'ratio<=1.3 above 2 seconds; seeded global batch shuffle; full recording coverage',
                'teacher_weight': .2, 'context_training': [[70, 0], [70, 1]], 'seed': SEED, 'smoke': smoke}
    config_path = folder / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != identity:
        raise ValueError('Changed training recipe; recovery refused')
    write_json(config_path, identity)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = load(training=True).cuda()
    torch.set_num_threads(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(.9, .98), weight_decay=.01, fused=True)
    blank = model.decoder.num_classes_with_blank - 1
    step, epoch, cursor, best = 0, 0, 0, float('inf')
    recovery = folder / 'recovery.pt'
    if recovery.exists():
        saved = torch.load(recovery, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Recovery identity differs')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.cuda()
        step, epoch, cursor, best = saved['step'], saved['epoch'], saved['cursor'], saved['best']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
    dev = official.manifest_rows(16 if smoke else 500)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    def save():
        pending = folder / 'recovery.pt.next'
        torch.save({'identity': identity, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'step': step, 'epoch': epoch, 'cursor': cursor, 'best': best,
                    'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, pending)
        pending.replace(recovery)
        torch.save({'model': model.state_dict()}, folder / 'latest.pt.next')
        (folder / 'latest.pt.next').replace(folder / 'latest.pt')
        commit()
    with ThreadPoolExecutor(1) as prefetch, GPUUtilization() as utilization, (folder / 'events.jsonl').open('a') as events:
        prepared = None
        while epoch < epochs and step < max_updates:
            if cursor >= len(plans[epoch]):
                epoch += 1; cursor = 0
                continue
            indices = plans[epoch][cursor][0]
            batch = [rows[i] for i in indices]
            # CPU WAV loading runs in a worker; GPU-native preprocessing avoids
            # repeated Python feature extraction and per-record device copies.
            if prepared is None:
                prepared = prefetch.submit(load_wave_batch, batch)
            wait_started = time.monotonic()
            wave, lengths = prepared.result()
            data_wait = time.monotonic() - wait_started
            next_epoch, next_cursor = epoch, cursor + 1
            if next_cursor >= len(plans[next_epoch]):
                next_epoch, next_cursor = next_epoch + 1, 0
            prepared = prefetch.submit(load_wave_batch, [rows[i] for i in plans[next_epoch][next_cursor][0]]) if next_epoch < epochs else None
            before = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step + 1, max_updates, peak=2e-4, warmup=300)
            for group in optimizer.param_groups:
                group['lr'] = lr
            log_probs, output_lengths = forward(model, wave, lengths)
            loss = loss_ctc(log_probs, output_lengths, [r['tokens'] for r in batch], blank)
            selected = [i for i, row in enumerate(batch) if targets.get(row['id'])]
            if selected:
                loss = loss + .2 * len(selected) / len(batch) * loss_ctc(
                    log_probs[selected], output_lengths[selected], [targets[batch[i]['id']] for i in selected], blank)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite pretrained CTC loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize()
            step += 1; cursor += 1
            event = {'step': step, 'epoch': epoch, 'cursor': cursor, 'loss': float(loss.detach()),
                     'lr': lr, 'grad_norm': float(norm), 'records': len(batch), 'teacher_records': len(selected),
                     'update_seconds': time.monotonic() - before,
                     'data_wait_seconds': data_wait,
                     'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
            if step % 25 == 0:
                event.update(utilization.summary())
            if step % (2 if smoke else 1000) == 0 or step == max_updates:
                event['dev'] = {str(ctx): quick_dev(model, dev, ctx) for ctx in (0, 1)}
                score = min(r['wer'] for r in event['dev'].values())
                if score < best:
                    best = score
                    torch.save({'model': model.state_dict()}, folder / 'best.pt.next')
                    (folder / 'best.pt.next').replace(folder / 'best.pt')
                    write_json(folder / 'best.json', {'step': step, 'quick_dev': event['dev'], 'weights_sha256': sha(folder / 'best.pt')})
            events.write(json.dumps(event) + '\n'); events.flush()
            if step % (2 if smoke else 100) == 0 or step == max_updates or time.monotonic() - started >= seconds:
                save()
                write_json(folder / 'progress.json', {**event, 'max_updates': max_updates,
                           'training_complete': step >= max_updates, 'elapsed_seconds': time.monotonic() - started,
                           'budget_exhausted': time.monotonic() - started >= seconds})
                commit()
            if time.monotonic() - started >= seconds:
                break
    if not smoke:
        best_path = folder / 'best.pt'
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True)['model'])
        model.eval().cpu()
        model.save_to(str(folder / 'selected.nemo'))
        write_json(folder / 'export.json', {'selected_sha256': sha(folder / 'selected.nemo'),
                   'selection': 'best quick Dev500 WER; official CPU streaming verification pending',
                   'seconds': time.monotonic() - started, 'step': step, 'best_quick_wer': best})
        commit()
    return json.loads((folder / 'progress.json').read_text())
