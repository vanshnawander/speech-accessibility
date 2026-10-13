"""Full-weight Moonshine refinement with an explicit Train-fitting objective.

Dev CER selects submission candidates; it does not stop Train optimization.
Checkpoints and sampler position survive Modal time slicing and interruption.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import moonshine_streaming_train_worker as base
from moonshine_refinement_utils import update_plan, learning_rate, token_weights

ROOT = Path('/runs/experiments/moonshine_refinement_v1')
SOURCE = base.OUT / 'continued_from_step_004449/main/best_step_006500'
SOURCE_SHA = 'fab8c4983cae2f11a793559ae59d6554973d8b7b094fa033616b5d04d0b8efc3'
TRAIN = base.DATA / 'full_finetuning_data/train.jsonl'
VALIDATION = base.DATA / 'finetuning_data/validation.jsonl'
SEED = 20261011


def atomic_json(path, value):
    """Replace one complete JSON record without exposing a partially written file."""
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(pending, path)


def audio_path(row, split='Train'):
    """Map local or source-volume manifest paths to the prepared audio volume."""
    path = Path(row['audio_filepath'])
    if str(path).startswith('/prepared/'):
        return str(path)
    if not path.is_absolute() and str(path).startswith('processed/'):
        return str(Path('/prepared') / path)
    if 'processed' in path.parts:
        return str(Path('/prepared').joinpath(*path.parts[path.parts.index('processed'):]))
    filename = path.name.replace('_16kHz.wav', '.wav')
    return str(Path('/prepared/processed') / split / row['speaker'] / filename)


def prepare(commit):
    """Build an audited, broader Train cache and exclude held-out Train speakers."""
    from transformers import AutoProcessor
    ROOT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'data'
    cache.mkdir(exist_ok=True)
    metadata = {'source_sha256': base.digest(SOURCE / 'model.safetensors'),
                'train_sha256': base.digest(TRAIN), 'validation_sha256': base.digest(VALIDATION),
                'dev_sha256': base.digest(base.DEV), 'max_duration': 60, 'max_label_tokens': 512,
                'schema': 1}
    if metadata['source_sha256'] != SOURCE_SHA:
        raise RuntimeError('Starting step-6500 weights changed')
    if (cache / 'report.json').is_file():
        report = json.loads((cache / 'report.json').read_text())
        if report['signature'] != metadata:
            raise RuntimeError('Training cache provenance changed')
        for split in ('train', 'validation'):
            if base.digest(cache / f'{split}.jsonl') != report['cache_sha256'][split]:
                raise RuntimeError(f'Training cache is incomplete: {split}')
        return report
    tokenizer = AutoProcessor.from_pretrained(str(SOURCE), local_files_only=True).tokenizer
    validation = [json.loads(line) for line in VALIDATION.open()]
    heldout_speakers = {row['speaker'] for row in validation}
    if len(validation) < 200:
        raise RuntimeError('At least 200 held-out Train examples required')
    rejected, counts, identifiers = {}, [0] * 4, set()
    for split, rows in [('validation', validation), ('train', (json.loads(line) for line in TRAIN.open()))]:
        pending = cache / f'{split}.jsonl.pending'
        accepted = 0
        with pending.open('w') as stream:
            for row in rows:
                reason = None
                if split == 'train' and row['speaker'] in heldout_speakers:
                    reason = 'heldout_speaker'
                elif not 0.5 <= float(row['duration']) <= metadata['max_duration']:
                    reason = 'duration'
                ids = [] if reason else tokenizer(row['text'], add_special_tokens=False)['input_ids']
                if not reason and not 0 < len(ids) < metadata['max_label_tokens']:
                    reason = 'target_length'
                if reason:
                    rejected[f'{split}:{reason}'] = rejected.get(f'{split}:{reason}', 0) + 1
                    continue
                if split == 'train':
                    if row['id'] in identifiers:
                        raise RuntimeError(f'Duplicate Train ID: {row["id"]}')
                    identifiers.add(row['id'])
                    from moonshine_refinement_utils import duration_bin
                    counts[duration_bin(float(row['duration']))] += 1
                row = {**row, 'audio_filepath': audio_path(row), 'tokens': ids + [tokenizer.eos_token_id]}
                stream.write(json.dumps(row) + '\n')
                accepted += 1
        if split == 'validation' and accepted < 200:
            raise RuntimeError('Filtering reduced held-out Train below 200')
        os.replace(pending, cache / f'{split}.jsonl')
    sample = []
    for line in (cache / 'train.jsonl').open():
        row = json.loads(line)
        if len(sample) < 16 or float(row['duration']) > 20 and sum(float(x['duration']) > 20 for x in sample) < 4:
            sample.append(row)
    for row in sample:
        audio = base.read_audio(row['audio_filepath'])
        if abs(len(audio) / 16000 - float(row['duration'])) > .11:
            raise RuntimeError(f'Audio duration mismatch: {row["id"]}')
    config = json.loads((SOURCE / 'config.json').read_text())
    vocab, hidden = config['vocab_size'], config['hidden_size']
    report = {'signature': metadata, 'train_records': sum(counts), 'duration_bins': counts,
              'bin_edges_seconds': [3, 8, 20, 60], 'rejected': rejected,
              'heldout_speakers_excluded': len(heldout_speakers), 'audio_preflight_records': len(sample),
              'cache_sha256': {s: base.digest(cache / f'{s}.jsonl') for s in ('train', 'validation')},
              'kfac_output_head_factor_fp32_gb': 4 * (vocab ** 2 + hidden ** 2) / 1e9,
              'kfac_assessment': 'Full output-head factors are expensive; variable-length masked Fisher scaling needs architecture-specific handling. Benchmark bounded SOAP gradient-covariance preconditioning instead.'}
    atomic_json(cache / 'report.json', report)
    commit()
    print(json.dumps({'event': 'data_audit', **report}), flush=True)
    return report


def read_cache(split):
    """Read the immutable tokenized cache with pre-resolved audio paths."""
    path = ROOT / f'data/{split}.jsonl'
    audit = json.loads((ROOT / 'data/report.json').read_text())
    if base.digest(path) != audit['cache_sha256'][split]:
        raise RuntimeError(f'Cache changed: {split}')
    return [json.loads(line) for line in path.open()]


def dev_sample(count):
    """Use the old fixed 200 examples for pilots, and balanced speaker sampling for training."""
    if count == 200:
        return base.dev_rows()
    rng = random.Random(SEED)
    speakers = {}
    with base.DEV.open(newline='') as stream:
        for row in csv.DictReader(stream):
            speaker = row.get('speaker') or row['id'].rsplit('_', 2)[0]
            speakers.setdefault(speaker, []).append(row)
    for rows in speakers.values():
        rng.shuffle(rows)
    names = sorted(speakers)
    rng.shuffle(names)
    selected = []
    while len(selected) < count:
        progressed = False
        for name in names:
            if speakers[name]:
                selected.append(speakers[name].pop())
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise RuntimeError('Dev sample exceeds available records')
    return selected


def loss_score(model, processor, rows, pool):
    """Compute deterministic token-weighted teacher-forced NLL without gradients."""
    import torch
    model.eval()
    total, tokens = 0., 0
    groups = base.batches(rows, max_items=32, max_padded_seconds=384, max_attention_cost=6000)
    with torch.inference_mode():
        for index, group in enumerate(groups, 1):
            inputs, labels = base.collate(processor, group, pool)
            n = int((labels != -100).sum())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite evaluation loss')
            total += float(loss) * n
            tokens += n
            if index % 100 == 0:
                print(json.dumps({'event': 'loss_pass_progress', 'batches': index,
                                  'total_batches': len(groups), 'nll': total / tokens}), flush=True)
    return total / tokens


def dev_score(model, processor, selected):
    """Score final 20-second-window transcripts using quick dual-reference WER/CER."""
    import torch
    import quick_dev_eval as quick
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    normalizer, totals, empty = EnglishTextNormalizer(), [0] * 4, 0
    model.eval()
    with torch.inference_mode():
        for index, row in enumerate(selected, 1):
            waveform = base.read_audio(audio_path(row, 'Dev'))
            pieces = []
            for start in range(0, len(waveform), 320000):
                audio = waveform[start:start + 320000]
                inputs = processor(audio, sampling_rate=16000, return_tensors='pt').to('cuda')
                limit = max(24, min(256, math.ceil(len(audio) / 16000 * 10) + 16))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    generated = model.generate(**inputs, max_new_tokens=limit, use_cache=True)
                pieces.append(processor.decode(generated[0], skip_special_tokens=True).strip())
            text = ' '.join(piece for piece in pieces if piece)
            empty += not bool(text)
            refs = [normalizer.norm(row['text'], apply_markup=True, remove_parentheses=flag) for flag in (False, True)]
            hypothesis = normalize_text(text)
            we, wn = quick.score_pair(hypothesis, refs)
            ce, cn = quick.score_pair(hypothesis, refs, chars=True)
            totals = [x + y for x, y in zip(totals, (we, wn, ce, cn))]
            if index % 50 == 0:
                print(json.dumps({'event': 'dev_pass_progress', 'records': index,
                                  'total_records': len(selected)}), flush=True)
    return {'records': len(selected), 'wer': totals[0] / totals[1], 'cer': totals[2] / totals[3],
            'empty_outputs': empty, 'scoring': 'quick dual-reference; final 20-second windows; not official SCTK'}


def optimizers(model, method, peak_lr):
    """Cover every trainable parameter; SOAP handles bounded hidden matrices."""
    import torch
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if method == 'adamw':
        groups = [{'params': [p for _, p in named if p.ndim > 1], 'weight_decay': 1e-4},
                  {'params': [p for _, p in named if p.ndim <= 1], 'weight_decay': 0.}]
        result = {'adamw': torch.optim.AdamW(groups, lr=peak_lr, betas=(.9, .98), fused=True)}
    elif method == 'soap':
        from soap import SOAP
        matrices = [p for name, p in named if p.ndim == 2 and 'embed' not in name and 'lm_head' not in name]
        ids = {id(p) for p in matrices}
        rest = [p for _, p in named if id(p) not in ids]
        result = {'soap': SOAP(matrices, lr=peak_lr, betas=(.9, .98), weight_decay=1e-4,
                               precondition_frequency=25, max_precond_dim=1024),
                  'adamw': torch.optim.AdamW(rest, lr=peak_lr, betas=(.9, .98), weight_decay=0., fused=True)}
    else:
        raise ValueError(method)
    covered = [id(p) for optimizer in result.values() for group in optimizer.param_groups for p in group['params']]
    if len(covered) != len(set(covered)) or set(covered) != {id(p) for _, p in named}:
        raise RuntimeError('Optimizer coverage is incomplete or duplicated')
    return result


def save_state(location, state, commit):
    """Keep two recoverable full trainer generations, then commit the mounted volume."""
    import torch
    pending = location / 'trainer.pending.pt'
    torch.save(state, pending)
    latest, previous = location / 'trainer.pt', location / 'trainer.previous.pt'
    if latest.exists():
        os.replace(latest, previous)
    os.replace(pending, latest)
    commit()


def run(commit, method='adamw', pilot=False, pilot_steps=40, max_epochs=8,
        peak_lr=1e-5, max_items=96, attention_cost=9000, accumulation=4,
        run_name='main', budget_seconds=21 * 3600):
    """Train all weights until the Train-fit goal, epoch cap, or resumable time slice.

    A Dev plateau never terminates this run. Fixed Train-probe loss controls
    plateau LR reductions; full Train NLL is checked every two epochs.
    """
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(12)
    audit = json.loads((ROOT / 'data/report.json').read_text())
    train_rows, heldout = read_cache('train'), read_cache('validation')
    random.Random(SEED).shuffle(train_rows)
    if pilot:
        train_rows = train_rows[:4096]
    probe = train_rows[:512]
    dev = dev_sample(200 if pilot else 500)
    epoch_steps = [len(update_plan(train_rows, SEED + epoch, max_items=max_items,
                                  attention_cost=attention_cost, accumulation=accumulation))
                   for epoch in range(max_epochs)]
    total_steps = min(pilot_steps, sum(epoch_steps)) if pilot else sum(epoch_steps)
    location = ROOT / ('pilots' if pilot else 'training') / run_name / method
    location.mkdir(parents=True, exist_ok=True)
    config = {'method': method, 'pilot': pilot, 'pilot_steps': pilot_steps if pilot else None,
              'data_signature': audit['signature'], 'source_step': 6500,
              'max_epochs': max_epochs, 'peak_lr': peak_lr, 'max_items': max_items,
              'attention_cost': attention_cost, 'accumulation': accumulation,
              'train_records': len(train_rows), 'epoch_steps': epoch_steps,
              'seed': SEED, 'dev_records': len(dev), 'train_probe_records': len(probe),
              'train_fit_target_nll': .03, 'all_parameters_trainable': True,
              'train_loss_weighting': 'valid target tokens including EOS',
              'dev_early_stopping': False, 'sampler_version': 2, 'schema': 1}
    config['soap_source_sha256'] = base.digest(Path('/app/soap.py'))
    config_file = location / 'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError('Resume configuration changed')
    atomic_json(config_file, config)
    if (location / 'result.json').exists():
        result = json.loads((location / 'result.json').read_text())
        if result['status'] != 'time_slice':
            return result
    processor = AutoProcessor.from_pretrained(str(SOURCE), local_files_only=True)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        str(SOURCE), local_files_only=True, dtype=torch.float32, attn_implementation='sdpa').to('cuda')
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.config.use_cache = False
    options = optimizers(model, method, peak_lr)
    step, epoch, offset, top = 0, 0, 0, []
    best_probe, bad_probe, lr_scale, full_nll = float('inf'), 0, 1., None
    restore = location / 'trainer.pt'
    if not restore.exists() and (location / 'trainer.previous.pt').exists():
        restore = location / 'trainer.previous.pt'
    if restore.exists():
        state = torch.load(restore, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise RuntimeError('Trainer provenance changed')
        model.load_state_dict(state['model'])
        for name, optimizer in options.items():
            optimizer.load_state_dict(state['optimizers'][name])
        step, epoch, offset = state['step'], state['epoch'], state['offset']
        top, best_probe, bad_probe, lr_scale = state['top'], state['best_probe'], state['bad_probe'], state['lr_scale']
        full_nll = state['full_train_nll']
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        del state
        # Ignore uncommitted log tails after a crash; durable checkpoints define progress.
        events = location / 'events.jsonl'
        if events.exists():
            good, tail = [], []
            for line in events.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    tail.append(line)
                    continue
                (good if record.get('step', 0) <= step else tail).append(line)
            if tail:
                (location / f'interrupted_tail_{time.time_ns()}.jsonl').write_text('\n'.join(tail) + '\n')
                events.write_text('\n'.join(good) + '\n')
    elif (location / 'baseline.json').exists():
        baseline = json.loads((location / 'baseline.json').read_text())
        best_probe = baseline['train_probe_nll']
        top = [{'step': 0, 'cer': baseline['dev']['cer'], 'wer': baseline['dev']['wer'],
                'dir': str(SOURCE), 'external_source': True}]
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({'event': 'ready', 'step': step, 'parameters': parameters,
                      'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                      'gpu': torch.cuda.get_device_name(), 'config': config}), flush=True)
    started, initial_step, train_sum, train_tokens = time.monotonic(), step, 0., 0
    status = 'max_epochs'
    with ThreadPoolExecutor(max_workers=12) as pool, ThreadPoolExecutor(max_workers=2) as prefetch:
        if not (location / 'baseline.json').exists():
            baseline = {'step': 0, 'train_probe_nll': loss_score(model, processor, probe, pool),
                        'heldout_nll': loss_score(model, processor, heldout, pool),
                        'dev': dev_score(model, processor, dev)}
            best_probe = baseline['train_probe_nll']
            top = [{'step': 0, 'cer': baseline['dev']['cer'], 'wer': baseline['dev']['wer'],
                    'dir': str(SOURCE), 'external_source': True}]
            atomic_json(location / 'baseline.json', baseline)
            commit()
            print(json.dumps({'event': 'baseline', **baseline}), flush=True)
        # The one-time baseline is not multiplied into every remaining update's ETA.
        started = time.monotonic()
        last_eval = None
        while epoch < max_epochs and step < total_steps:
            plan = update_plan(train_rows, SEED + epoch, max_items=max_items,
                               attention_cost=attention_cost, accumulation=accumulation)
            remaining = plan[offset:]
            pending = deque()
            batches = [batch for update in remaining for batch in update]
            submitted = 0
            for _ in range(min(2, len(batches))):
                pending.append(prefetch.submit(base.load_batch_audio, [train_rows[i] for i in batches[submitted]], pool))
                submitted += 1
            for update in remaining:
                wall = time.monotonic()
                model.train()
                for optimizer in options.values():
                    optimizer.zero_grad(set_to_none=True)
                lr = learning_rate(step + 1, total_steps, peak=peak_lr) * lr_scale
                for optimizer in options.values():
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                weighted_loss, n_tokens, actual_samples, padded_samples = 0., 0, 0, 0
                for indices, weight in zip(update, token_weights(update, train_rows)):
                    audio = pending.popleft().result()
                    if submitted < len(batches):
                        pending.append(prefetch.submit(base.load_batch_audio, [train_rows[i] for i in batches[submitted]], pool))
                        submitted += 1
                    rows = [train_rows[i] for i in indices]
                    inputs, labels = base.collate(processor, rows, pool, audio=audio)
                    count = int((labels != -100).sum())
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = model(**inputs, labels=labels, use_cache=False).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite loss at step {step + 1}')
                    (loss * weight).backward()
                    weighted_loss += float(loss.detach()) * weight
                    n_tokens += count
                    actual_samples += sum(len(a) for a in audio)
                    padded_samples += len(audio) * max(len(a) for a in audio)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                for optimizer in options.values():
                    optimizer.step()
                step += 1
                offset += 1
                train_sum += weighted_loss * n_tokens
                train_tokens += n_tokens
                torch.cuda.synchronize()
                elapsed = time.monotonic() - started
                event = {'step': step, 'epoch': epoch + 1, 'train_loss': weighted_loss,
                         'online_train_nll': train_sum / train_tokens, 'lr': lr, 'grad_norm': float(grad),
                         'records': sum(len(batch) for batch in update), 'target_tokens': n_tokens,
                         'audio_seconds': actual_samples / 16000, 'padding_efficiency': actual_samples / padded_samples,
                         'microbatch_duration_min_max': [
                             [min(float(train_rows[i]['duration']) for i in batch),
                              max(float(train_rows[i]['duration']) for i in batch)] for batch in update],
                         'duration_ranges_in_update': sorted({float(train_rows[i]['duration']) for batch in update for i in batch})[::max(1, sum(len(batch) for batch in update) // 8)],
                         'step_seconds': time.monotonic() - wall, 'elapsed_seconds': elapsed,
                         'eta_seconds_including_observed_evaluation_overhead': (total_steps - step) * elapsed / max(1, step - initial_step),
                         'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
                         'gpu_reserved_gb': torch.cuda.memory_reserved() / 1e9}
                with (location / 'events.jsonl').open('a') as stream:
                    stream.write(json.dumps(event) + '\n')
                if step <= 5 or step % 10 == 0 or pilot:
                    print(json.dumps(event), flush=True)
                end_epoch = offset == len(plan)
                evaluate = step % (20 if pilot else 250) == 0 or step == total_steps or end_epoch
                if evaluate:
                    last_eval = {'step': step, 'epoch': epoch + offset / len(plan),
                                 'train_probe_nll': loss_score(model, processor, probe, pool),
                                 'heldout_nll': loss_score(model, processor, heldout, pool),
                                 'dev': dev_score(model, processor, dev)}
                    if last_eval['train_probe_nll'] < best_probe - 1e-4:
                        best_probe, bad_probe = last_eval['train_probe_nll'], 0
                        base.save_model(model, location / 'best_train_fit', tokenizer_source=SOURCE)
                    else:
                        bad_probe += 1
                        if bad_probe % 4 == 0:
                            lr_scale = max(.125, lr_scale / 2)
                    qualifies = len(top) < 5 or last_eval['dev']['cer'] < max(item['cer'] for item in top)
                    if qualifies:
                        destination = location / f'dev_step_{step:06d}'
                        base.save_model(model, destination, tokenizer_source=SOURCE)
                        top.append({'step': step, 'cer': last_eval['dev']['cer'], 'wer': last_eval['dev']['wer'], 'dir': str(destination)})
                        top.sort(key=lambda item: (item['cer'], item['wer']))
                        # Older trainer generations may still refer to a checkpoint
                        # that has left the current top five. Keep its files until
                        # the experiment is complete and archived.
                        top = top[:5]
                    last_eval.update({'top_dev_checkpoints': top, 'best_train_probe_nll': best_probe,
                                      'train_plateau_evals': bad_probe, 'lr_scale': lr_scale})
                    atomic_json(location / f'eval_{step:06d}.json', last_eval)
                    print(json.dumps({'event': 'evaluation', **last_eval}), flush=True)
                if end_epoch:
                    epoch += 1
                    offset = 0
                    if not pilot and epoch % 2 == 0:
                        full_nll = loss_score(model, processor, train_rows, pool)
                        atomic_json(location / f'full_train_epoch_{epoch:02d}.json',
                                    {'step': step, 'records': len(train_rows), 'token_weighted_nll': full_nll})
                        print(json.dumps({'event': 'full_train_loss', 'step': step, 'epoch': epoch, 'nll': full_nll}), flush=True)
                expired = time.monotonic() - started > budget_seconds
                if evaluate or step % 100 == 0 or expired:
                    save_state(location, {'config': config, 'model': model.state_dict(),
                                         'optimizers': {name: option.state_dict() for name, option in options.items()},
                                         'step': step, 'epoch': epoch, 'offset': offset, 'top': top,
                                         'best_probe': best_probe, 'bad_probe': bad_probe, 'lr_scale': lr_scale,
                                         'full_train_nll': full_nll, 'cpu_rng': torch.get_rng_state(),
                                         'cuda_rng': torch.cuda.get_rng_state()}, commit)
                if full_nll is not None and full_nll <= config['train_fit_target_nll']:
                    status = 'train_fit_target_reached'
                    break
                if expired:
                    status = 'time_slice'
                    break
                if step >= total_steps or end_epoch:
                    break
            if status != 'max_epochs':
                break
        base.save_model(model, location / 'last_weights', tokenizer_source=SOURCE)
        if last_eval is None and status == 'time_slice':
            # A slice boundary is not an evaluation boundary. Report the actual
            # older measurement with its own step, rather than recomputing Dev
            # or attributing baseline metrics to the just-updated weights.
            prior = [json.loads(path.read_text()) for path in location.glob('eval_*.json')]
            prior = [record for record in prior if record['step'] <= step]
            last_eval = max(prior, key=lambda record: record['step']) if prior else json.loads(
                (location / 'baseline.json').read_text())
        if last_eval is None:
            last_eval = {'step': step, 'train_probe_nll': loss_score(model, processor, probe, pool),
                         'heldout_nll': loss_score(model, processor, heldout, pool),
                         'dev': dev_score(model, processor, dev)}
            save_state(location, {'config': config, 'model': model.state_dict(),
                                 'optimizers': {name: option.state_dict() for name, option in options.items()},
                                 'step': step, 'epoch': epoch, 'offset': offset, 'top': top,
                                 'best_probe': best_probe, 'bad_probe': bad_probe, 'lr_scale': lr_scale,
                                 'full_train_nll': full_nll, 'cpu_rng': torch.get_rng_state(),
                                 'cuda_rng': torch.cuda.get_rng_state()}, commit)
    result = {'status': status, 'method': method, 'completed_step': step, 'epoch': epoch,
              'last_eval': last_eval, 'best_dev': top[0], 'top_dev_checkpoints': top,
              'full_train_nll': full_nll, 'best_train_probe_nll': best_probe,
              'baseline': json.loads((location / 'baseline.json').read_text()),
              'elapsed_seconds': time.monotonic() - started,
              'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
              'run_dir': str(location)}
    atomic_json(location / 'result.json', result)
    commit()
    print(json.dumps({'event': 'result', **result}), flush=True)
    return result
