"""Full-weight Parakeet Ultra Track 1 refinement with an explicit Train-fitting objective.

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
from parakeet_refinement_utils import update_plan, record_weights as token_weights
from moonshine_refinement_utils import learning_rate
import parakeet_refinement_backend as backend

ROOT = Path('/runs/experiments/parakeet_ultra_refinement_v1')
SOURCE = Path('/runs/experiments/parakeet_ultra_full_from_merged_v2/main/last_model')
SOURCE_SHA = '8fecc6e7ecb091809992db111ef1fe6ee24e92fda373473978819b11fd5d0472'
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
    from parakeet_refinement_backend import load_processor
    ROOT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'data'
    cache.mkdir(exist_ok=True)
    metadata = {'source_sha256': base.digest(SOURCE / 'model.safetensors'),
                'train_sha256': base.digest(TRAIN), 'validation_sha256': base.digest(VALIDATION),
                'dev_sha256': base.digest(base.DEV), 'max_duration': 60, 'max_label_tokens': 512,
                'schema': 1}
    if metadata['source_sha256'] != SOURCE_SHA:
        raise RuntimeError('Starting full-weight step-300 weights changed')
    if (cache / 'report.json').is_file():
        report = json.loads((cache / 'report.json').read_text())
        if report['signature'] != metadata:
            raise RuntimeError('Training cache provenance changed')
        for split in ('train', 'validation'):
            if base.digest(cache / f'{split}.jsonl') != report['cache_sha256'][split]:
                raise RuntimeError(f'Training cache is incomplete: {split}')
        return report
    tokenizer = load_processor(SOURCE).tokenizer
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
                row = {**row, 'audio_filepath': audio_path(row), 'tokens': ids}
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
    vocab, hidden = config['vocab_size'], config['decoder_hidden_size']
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


class LossPassTimeSlice(RuntimeError):
    """Signal a committed partial loss pass that should continue in another worker."""


def loss_score(model, processor, rows, pool, *, progress_file=None,
               checkpoint_step=None, deadline=None, commit=None):
    """Average per-record target-normalized TDT NLL, matching native mean reduction."""
    import torch
    model.eval()
    total, records = 0., 0
    plan = update_plan(rows, SEED, max_items=32, accumulation=1)
    done = 0
    if progress_file is not None:
        import hashlib
        signature = hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()
        identity = {'checkpoint_step':checkpoint_step,'records_total':len(rows),
                    'batches_total':len(plan),'plan_sha256':signature}
        if progress_file.exists():
            saved = json.loads(progress_file.read_text())
            if any(saved.get(key) != value for key,value in identity.items()):
                raise RuntimeError('Loss-pass checkpoint or sampler changed')
            done, total, records = saved['batches_done'], saved['weighted_nll_sum'], saved['records_done']
            if not 0 <= done <= len(plan) or records != sum(len(group[0]) for group in plan[:done]):
                raise RuntimeError('Loss-pass progress is inconsistent')
        def save_progress():
            atomic_json(progress_file,{**identity,'batches_done':done,
                                      'weighted_nll_sum':total,'records_done':records})
            if commit is not None:
                commit()
    with torch.no_grad():
        for index in range(done,len(plan)):
            if deadline is not None and time.monotonic() >= deadline:
                if progress_file is None:
                    raise RuntimeError('A sliced loss pass requires durable progress')
                save_progress()
                raise LossPassTimeSlice('Full-Train loss pass saved for continuation')
            group = plan[index]
            batch = [rows[i] for i in group[0]]
            loss = backend.batch_loss(model, processor, batch, pool, checkpoint=False)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite evaluation TDT loss')
            total += float(loss) * len(batch)
            records += len(batch)
            done = index+1
            if done % 100 == 0:
                if progress_file is not None:
                    save_progress()
                print(json.dumps({'event': 'loss_pass_progress', 'batches': done,
                                  'total_batches': len(plan), 'nll': total / records}), flush=True)
    if progress_file is not None:
        save_progress()
    return total / records


def dev_score(model, processor, selected):
    """Decode entire utterances with greedy TDT and encoder-derived stopping for Track 1."""
    return backend.dev_score(model, processor, selected, audio_path)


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
                  'adamw': torch.optim.AdamW([{'params': [p for p in rest if p.ndim > 1], 'weight_decay': 1e-4},
                            {'params': [p for p in rest if p.ndim <= 1], 'weight_decay': 0.}],
                            lr=peak_lr, betas=(.9, .98), fused=True)}
    else:
        raise ValueError(method)
    covered = [id(p) for optimizer in result.values() for group in optimizer.param_groups for p in group['params']]
    if len(covered) != len(set(covered)) or set(covered) != {id(p) for _, p in named}:
        raise RuntimeError('Optimizer coverage is incomplete or duplicated')
    return result


def full_train_audit_due(pilot, epoch, max_epochs, step, total_steps, offset):
    """Reserve exhaustive loss evaluation for the final, frozen training weights."""
    return not pilot and offset == 0 and epoch > 0 and (epoch >= max_epochs or step >= total_steps)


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
        peak_lr=5e-6, max_items=32, attention_cost=6000, accumulation=4,
        run_name='main', budget_seconds=21 * 3600, precision='bf16'):
    """Train all weights until the Train-fit goal, epoch cap, or resumable time slice.

    A Dev plateau never terminates this run. Fixed Train-probe loss controls
    plateau LR reductions; full Train NLL is checked every two epochs.
    """
    import torch
    if precision not in ('bf16', 'fp32'):
        raise ValueError('precision must be bf16 or fp32')
    from parakeet_refinement_backend import load_processor, load_model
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
              'data_signature': audit['signature'], 'source_step': 'full_300_from_merged_lora_4600',
              'max_epochs': max_epochs, 'peak_lr': peak_lr, 'max_items': max_items,
              'attention_cost': attention_cost, 'accumulation': accumulation,
              'train_records': len(train_rows), 'epoch_steps': epoch_steps,
              'seed': SEED, 'dev_records': len(dev), 'train_probe_records': len(probe),
              'train_fit_target_nll': .03, 'all_parameters_trainable': True,
              'train_loss_weighting': 'mean per-record target-normalized TDT NLL; sample-weighted accumulation',
              'dev_early_stopping': False, 'sampler_version': 2, 'schema': 1}
    config['tdt_backend'] = 'checkpointed joint log probabilities; analytic anti-diagonal DP backward'
    config['soap_source_sha256'] = base.digest(Path('/app/soap.py'))
    if precision == 'fp32':
        config['training_precision'] = 'fp32'
    config_file = location / 'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError('Resume configuration changed')
    atomic_json(config_file, config)
    if (location / 'result.json').exists():
        result = json.loads((location / 'result.json').read_text())
        if result['status'] != 'time_slice':
            return result
    processor = load_processor(SOURCE)
    model = load_model(SOURCE)
    model._tdt_autocast_enabled = precision == 'bf16'
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.config.use_cache = False
    backend.verify_loss(model, processor, train_rows[:2])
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
    def checkpoint_state():
        """Commit all model, optimizer, sampler, RNG and scheduler state together."""
        save_state(location, {'config':config,'model':model.state_dict(),
                              'optimizers':{name:option.state_dict() for name,option in options.items()},
                              'step':step,'epoch':epoch,'offset':offset,'top':top,
                              'best_probe':best_probe,'bad_probe':bad_probe,'lr_scale':lr_scale,
                              'full_train_nll':full_nll,'cpu_rng':torch.get_rng_state(),
                              'cuda_rng':torch.cuda.get_rng_state()},commit)
    def finish_full_train_epoch(pool):
        """Evaluate the frozen epoch-boundary weights with durable partial progress."""
        report_path = location/f'full_train_epoch_{epoch:02d}.json'
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report['step'] != step or report['records'] != len(train_rows):
                raise RuntimeError('Full-Train report belongs to different weights or data')
            return report['mean_record_normalized_tdt_nll']
        value = loss_score(model,processor,train_rows,pool,
                           progress_file=location/f'full_train_epoch_{epoch:02d}.progress.json',
                           checkpoint_step=step,
                           deadline=started+max(0,budget_seconds-1800),commit=commit)
        atomic_json(report_path,{'step':step,'records':len(train_rows),
                                 'mean_record_normalized_tdt_nll':value})
        commit()
        print(json.dumps({'event':'full_train_loss','step':step,'epoch':epoch,'nll':value}),flush=True)
        return value
    with ThreadPoolExecutor(max_workers=12) as pool, ThreadPoolExecutor(max_workers=2) as prefetch:
        # Precision migration changes the loss computation, so initialize an explicit
        # fixed-probe reference at restored weights instead of comparing BF16 NLL.
        if precision == 'fp32' and not (location / 'precision_baseline.json').exists():
            best_probe = loss_score(model, processor, probe, pool)
            bad_probe = 0
            atomic_json(location / 'precision_baseline.json', {
                'step': step, 'train_probe_nll': best_probe, 'precision': precision,
                'note': 'FP32 fixed-probe reference at migrated weights; BF16 history is not comparable'})
            commit()
        elif precision == 'fp32' and not math.isfinite(best_probe):
            best_probe = json.loads((location / 'precision_baseline.json').read_text())['train_probe_nll']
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
        # Evaluation cadence is an operational policy, independent of optimizer
        # state and the immutable learning configuration in existing checkpoints.
        atomic_json(location/'evaluation_policy.json', {
            'version': 2, 'effective_from_step': step,
            'full_train_loss': 'final_epoch_only', 'routine_interval_updates': 250,
            'train_probe_records': len(probe), 'heldout_records': len(heldout),
            'dev_records': len(dev),
            'reason': 'Avoid repeated exhaustive scans of 325k Train records during learning'})
        commit()
        while ((epoch < max_epochs and step < total_steps) or
               (full_train_audit_due(pilot, epoch, max_epochs, step, total_steps, offset) and
                not (location/f'full_train_epoch_{epoch:02d}.json').exists())):
            if full_train_audit_due(pilot, epoch, max_epochs, step, total_steps, offset):
                try:
                    full_nll = finish_full_train_epoch(pool)
                except LossPassTimeSlice:
                    status = 'time_slice'
                    break
                checkpoint_state()
                if full_nll <= config['train_fit_target_nll']:
                    status = 'train_fit_target_reached'
                    break
            if epoch >= max_epochs or step >= total_steps:
                break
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
                backend.training_mode(model)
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
                    count = len(rows)
                    loss = backend.batch_loss(model, processor, rows, pool, audio=audio)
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
                         'records': sum(len(batch) for batch in update), 'loss_weight_records': n_tokens,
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
                        backend.save_model(model, location / 'best_train_fit', tokenizer_source=SOURCE)
                    else:
                        bad_probe += 1
                        if bad_probe % 4 == 0:
                            lr_scale = max(.125, lr_scale / 2)
                    qualifies = len(top) < 5 or last_eval['dev']['cer'] < max(item['cer'] for item in sorted(top, key=lambda x: x['cer'])[:5]) or last_eval['dev']['wer'] < max(item['wer'] for item in sorted(top, key=lambda x: x['wer'])[:5])
                    if qualifies:
                        destination = location / f'dev_step_{step:06d}'
                        backend.save_model(model, destination, tokenizer_source=SOURCE)
                        top.append({'step': step, 'cer': last_eval['dev']['cer'], 'wer': last_eval['dev']['wer'], 'dir': str(destination)})
                        top.sort(key=lambda item: (item['cer'], item['wer']))
                        # Older trainer generations may still refer to a checkpoint
                        # that has left the current top five. Keep its files until
                        # the experiment is complete and archived.
                        keep = sorted(top, key=lambda x: (x['cer'], x['wer']))[:5] + sorted(top, key=lambda x: (x['wer'], x['cer']))[:5]
                        top = list({x['step']: x for x in keep}.values())
                    last_eval.update({'top_dev_checkpoints': top, 'best_train_probe_nll': best_probe,
                                      'train_plateau_evals': bad_probe, 'lr_scale': lr_scale})
                    atomic_json(location / f'eval_{step:06d}.json', last_eval)
                    print(json.dumps({'event': 'evaluation', **last_eval}), flush=True)
                if end_epoch:
                    epoch += 1
                    offset = 0
                    if full_train_audit_due(pilot, epoch, max_epochs, step, total_steps, offset):
                        # This checkpoint must precede the potentially multi-hour
                        # evaluation, including at the final epoch boundary.
                        checkpoint_state()
                        try:
                            full_nll = finish_full_train_epoch(pool)
                        except LossPassTimeSlice:
                            status = 'time_slice'
                            break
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
        backend.save_model(model, location / 'last_weights', tokenizer_source=SOURCE)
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
              'last_eval': last_eval, 'best_dev': min(top, key=lambda x: (x['wer'], x['cer'])), 'top_dev_checkpoints': top,
              'full_train_nll': full_nll, 'best_train_probe_nll': best_probe,
              'baseline': json.loads((location / 'baseline.json').read_text()),
              'elapsed_seconds': time.monotonic() - started,
              'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
              'run_dir': str(location)}
    atomic_json(location / 'result.json', result)
    commit()
    print(json.dumps({'event': 'result', **result}), flush=True)
    return result
