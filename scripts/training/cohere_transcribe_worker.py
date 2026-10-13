"""Cohere ASR: Modal-only staging, Dev decoding, and full-weight Train fitting.

Uses the existing GLM worker's audited Dev manifest, WAV reader, and official
SCTK scorer. No model, audio, or predictions are downloaded to the host.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import glm_asr_nano_dev_worker as official
from moonshine_refinement_utils import update_plan, learning_rate, token_weights
from cohere_decoding import reassemble_english

MODEL_ID = "CohereLabs/cohere-transcribe-03-2026"
REVISION = "d552dadc2922ba6f6c1f994f8db904d52dcaf942"
MODEL = Path("/model/cohere-transcribe-03-2026")
ROOT = Path("/runs/experiments/cohere_transcribe_20261012_v1")
EVAL = ROOT / "evaluations"
SEED = 20261012
sha256 = official.sha256
write_json = official.write_json


def name_check(name):
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError("Run name must be a single path component")
    return name


def stage(commit):
    from huggingface_hub import snapshot_download
    MODEL.mkdir(parents=True, exist_ok=True)
    marker = MODEL / "revision.json"
    if marker.exists():
        info = json.loads(marker.read_text())
        if info["revision"] != REVISION or sha256(MODEL / "model.safetensors") != info["weights_sha256"]:
            raise RuntimeError("Staged checkpoint identity changed")
        return {**info, "cached": True}
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=str(MODEL),
                      allow_patterns=["*.json", "*.safetensors", "*.model"])
    info = {"model": MODEL_ID, "revision": REVISION,
            "weights_sha256": sha256(MODEL / "model.safetensors"), "path": str(MODEL)}
    write_json(marker, info)
    commit()
    return info


def model_load(checkpoint=None, training=False):
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    if not (MODEL / "revision.json").is_file():
        raise RuntimeError("Stage the checkpoint first")
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        str(checkpoint or MODEL), local_files_only=True, dtype=torch.float32).to("cuda")
    if training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        # Training must not split whole-recording transcripts across audio chunks.
        # The encoder has capacity for these 60-second clips; inference retains
        # the original processor's native chunk/reassembly policy.
        processor.feature_extractor.max_audio_clip_s = 60.0
        if not all(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Full-weight training requires every parameter trainable")
    return model, processor


def prepare(commit):
    """Use broad Train manifest; exclude every heldout/Dev speaker, no truncation."""
    from transformers import AutoProcessor
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    source = Path("/runs/main/finetuning_data")
    train_source = Path("/runs/main/full_finetuning_data/train.jsonl")
    signature = {"revision": REVISION, "train_sha256": sha256(train_source),
                 "validation_sha256": sha256(source / "validation.jsonl"),
                 "dev_sha256": official.SOURCE_SHA256, "max_audio_seconds": 60,
                 "max_target_tokens": 511, "language": "en", "punctuation": True,
                 "schema": 2}
    marker = data / "report.json"
    if marker.exists():
        report = json.loads(marker.read_text())
        if report["signature"] != signature:
            raise RuntimeError("Data provenance changed")
        for split, digest in report["cache_sha256"].items():
            if sha256(data / f"{split}.jsonl") != digest:
                raise RuntimeError("Tokenized cache changed")
        return report
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    val = [json.loads(line) for line in (source / "validation.jsonl").open()]
    if len(val) != 200 or len({r["speaker"] for r in val}) != 20:
        raise RuntimeError("Expected 200 heldout recordings from 20 Train speakers")
    heldout = {r["speaker"] for r in val}
    dev = official.manifest_rows()
    dev_speakers = {r["speaker"] for r in dev}
    if heldout & dev_speakers:
        raise RuntimeError("Heldout Train speakers overlap Dev")
    counts, rejected, train_speakers = {}, {}, set()
    for split, rows in (("validation", val), ("train", (json.loads(line) for line in train_source.open()))):
        seen = set()
        pending = data / f"{split}.jsonl.next"
        counts[split] = 0
        with pending.open("w", encoding="utf-8") as stream:
            for row in rows:
                if row["id"] in seen:
                    raise RuntimeError("Duplicate training/validation ID")
                seen.add(row["id"])
                if row["speaker"] in dev_speakers:
                    raise RuntimeError("Speaker leakage in prepared manifests")
                if split == "train" and row["speaker"] in heldout:
                    rejected["heldout_speaker"] = rejected.get("heldout_speaker", 0) + 1
                    continue
                duration = float(row["duration"])
                ids = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
                if not math.isfinite(duration) or not .5 <= duration <= 60 or not 0 < len(ids) <= 511:
                    rejected[split] = rejected.get(split, 0) + 1
                    continue
                path = Path(row["audio_filepath"])
                if path.parts[:4] != ("/", "prepared", "processed", "Train") or len(path.parts) != 6 or path.parts[4] != row["speaker"]:
                    raise RuntimeError(f"Unexpected prepared audio path: {path}")
                stream.write(json.dumps({**row, "tokens": ids + [processor.tokenizer.eos_token_id]}) + "\n")
                counts[split] += 1
                if split == "train":
                    train_speakers.add(row["speaker"])
        pending.replace(data / f"{split}.jsonl")
    if counts["validation"] != 200 or counts["train"] < 200_000:
        raise RuntimeError(f"Unexpected eligible split counts: {counts}")
    report = {"signature": signature, "counts": counts, "rejected": rejected,
              "train_speakers": len(train_speakers), "heldout_speakers": sorted(heldout),
              "dev_speakers": len(dev_speakers), "dev_used_for_training": False,
              "cache_sha256": {s: sha256(data / f"{s}.jsonl") for s in counts}}
    write_json(marker, report)
    commit()
    return report


def target_sequences(prompt, tokens):
    """Teacher force prompt + text; score only text and EOS, aligned to logits."""
    if not prompt or not tokens:
        raise ValueError("Nonempty decoder prompt and targets required")
    sequence = list(prompt) + list(tokens)
    return sequence[:-1], [-100] * (len(prompt) - 1) + list(tokens)


def validate_training_chunks(chunks, count):
    """A single full clip may be tagged None or chunk 0 by the energy fast path."""
    if (len(chunks) != count or [sample for sample, _ in chunks] != list(range(count))
            or any(chunk not in (None, 0) for _, chunk in chunks)):
        raise RuntimeError("Training clips must map one-to-one to targets")


def capped_record_flags(chunks, unfinished, count):
    """Map an unfinished native chunk to its original full-recording ID."""
    flags = [False] * count
    for index in unfinished:
        flags[chunks[index][0]] = True
    return flags


def collate(processor, rows, readers):
    import torch
    audios = list(readers.map(official.read_audio, [
        {"id": r["id"], "path": r["audio_filepath"], "duration": float(r["duration"])} for r in rows]))
    inputs = processor(audios, sampling_rate=16000, language="en", punctuation=True, return_tensors="pt")
    chunks = inputs.pop("audio_chunk_index")
    validate_training_chunks(chunks, len(rows))
    prompt = processor.get_decoder_prompt_ids(language="en", punctuation=True)
    sequences = [target_sequences(prompt, r["tokens"]) for r in rows]
    longest = max(len(s[0]) for s in sequences)
    decoder = torch.full((len(rows), longest), processor.tokenizer.pad_token_id, dtype=torch.long)
    labels = torch.full_like(decoder, -100)
    mask = torch.zeros_like(decoder)
    for index, (ids, targets) in enumerate(sequences):
        decoder[index, :len(ids)] = torch.tensor(ids)
        labels[index, :len(ids)] = torch.tensor(targets)
        mask[index, :len(ids)] = 1
    inputs["decoder_input_ids"] = decoder
    inputs["decoder_attention_mask"] = mask
    inputs["labels"] = labels
    return inputs.to("cuda")


def loss_value(model, inputs):
    """Cohere loss uses aligned labels; check this against explicit CE in smoke."""
    return model(**inputs, use_cache=False).loss


def validation_loss(model, processor, rows, readers):
    import torch
    model.eval()
    total, count = 0., 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for offset in range(0, len(rows), 4):
            inputs = collate(processor, rows[offset:offset + 4], readers)
            value = loss_value(model, inputs)
            if not torch.isfinite(value):
                raise RuntimeError("Nonfinite heldout loss")
            tokens = int((inputs["labels"] != -100).sum())
            total += float(value) * tokens
            count += tokens
    model.train()
    return total / count


def read_cache():
    report = json.loads((ROOT / 'data/report.json').read_text())
    data = {}
    for split, digest in report['cache_sha256'].items():
        path = ROOT / f'data/{split}.jsonl'
        if sha256(path) != digest:
            raise RuntimeError('Training cache changed')
        data[split] = [json.loads(line) for line in path.open()]
    return report, data


def plan(rows, epoch):
    return update_plan(rows, SEED + epoch, max_items=8, padded_seconds=120,
                       attention_cost=7200, accumulation=4)


def quick_dev(model, processor, count=500):
    """Same normalization and dual-reference metric as existing training probes."""
    import torch
    import quick_dev_eval as quick
    from normalize_hyp import normalize_text
    rng = random.Random(SEED)
    speakers = {}
    for row in official.manifest_rows():
        speakers.setdefault(row['speaker'], []).append(row)
    for rows in speakers.values():
        rng.shuffle(rows)
    names = sorted(speakers)
    rng.shuffle(names)
    chosen = []
    while len(chosen) < count:
        for name in names:
            if speakers[name] and len(chosen) < count:
                chosen.append(speakers[name].pop())
    totals = [0] * 4
    empty = 0
    capped = 0
    model.eval()
    old_max = processor.feature_extractor.max_audio_clip_s
    processor.feature_extractor.max_audio_clip_s = 35.0
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for row in chosen:
                audio = official.read_audio({'id': row['id'], 'path': row['audio_filepath'], 'duration': float(row['duration'])})
                inputs = processor([audio], sampling_rate=16000, language='en', punctuation=True, return_tensors='pt')
                chunks = inputs.pop('audio_chunk_index')
                inputs = inputs.to('cuda', dtype=torch.bfloat16)
                output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True)
                prompt = inputs['decoder_input_ids'].shape[1]
                if any(not (sequence[prompt:] == model.config.eos_token_id).any() for sequence in output):
                    output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=1000, use_cache=True)
                    capped += any(not (sequence[prompt:] == model.config.eos_token_id).any() for sequence in output)
                text = reassemble_english(processor.tokenizer.decode(output, skip_special_tokens=True), chunks)[0]
                refs = [row['norm_text_with_disfluency'], row['norm_text_without_disfluency']]
                hypothesis = normalize_text(text)
                we, wn = quick.score_pair(hypothesis, refs)
                ce, cn = quick.score_pair(hypothesis, refs, chars=True)
                totals = [a + b for a, b in zip(totals, (we, wn, ce, cn))]
                empty += not bool(text.strip())
    finally:
        processor.feature_extractor.max_audio_clip_s = old_max
        model.train()
    return {'records': count, 'wer': totals[0] / totals[1], 'cer': totals[2] / totals[3],
            'empty_outputs': empty, 'generation_cap_records': capped,
            'scoring': 'quick normalized dual-reference; not full official SCTK'}


def freeze_batchnorm(model):
    import torch
    # Match the existing Parakeet recipe; affine parameters remain trainable.
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def fit_loss(model, processor, rows, readers):
    import torch
    total, tokens = 0., 0
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for index, groups in enumerate(plan(rows, 0), 1):
            for group in groups:
                inputs = collate(processor, [rows[i] for i in group], readers)
                loss = loss_value(model, inputs)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite fixed-weight loss')
                n = int((inputs['labels'] != -100).sum())
                total += float(loss) * n
                tokens += n
            if index % 100 == 0:
                print(json.dumps({'event': 'loss_pass', 'updates': index, 'token_nll': total / tokens}), flush=True)
    model.train()
    freeze_batchnorm(model)
    return total / tokens


def train(commit, run_name='full_adamw_v1', smoke=False, stop_after=0,
          budget_seconds=20 * 3600, max_epochs=8):
    """Full FP32 master weights/BF16 compute, recoverable exact sampler, Train fitting."""
    import numpy as np
    import torch
    import transformers
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    name_check(run_name)
    if not 1 <= max_epochs <= 8:
        raise ValueError('Epoch budget must be in 1..8')
    out = ROOT / 'training' / run_name
    out.mkdir(parents=True, exist_ok=True)
    report, data = read_cache()
    if smoke:
        data['train'] = sorted(data['train'], key=lambda r: float(r['duration']), reverse=True)[:16]
        data['validation'] = data['validation'][:8]
    train_rows = data['train']
    probe = sorted(train_rows, key=lambda r: hashlib.sha256(r['id'].encode()).digest())[:512 if not smoke else 8]
    plans = [plan(train_rows, epoch) for epoch in range(max_epochs)] if not smoke else [plan(train_rows, 0)]
    total_steps = sum(len(p) for p in plans) if not smoke else 4
    signature = {'revision': REVISION, 'cache_sha256': report['cache_sha256'],
                 'full_weights': True, 'master_dtype': 'float32', 'compute_dtype': 'bfloat16',
                 'smoke': smoke, 'max_epochs': max_epochs, 'target_steps': total_steps,
                 'max_microbatch': 8, 'padded_seconds': 120, 'attention_cost': 7200, 'accumulation': 4,
                 'peak_lr': 1e-5, 'seed': SEED, 'optimizer': 'adamw', 'betas': [.9, .98],
                 'matrix_weight_decay': 1e-4, 'gradient_clip': 1., 'batchnorm_running_stats': 'frozen',
                 'dev_stops_training': False, 'fit_target_nll': .03, 'checkpoint_every': 100,
                 'validation_every': 250, 'transformers': transformers.__version__, 'schema': 2}
    config_path = out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != signature:
        raise RuntimeError('Resume config/provenance differs')
    write_json(config_path, signature)
    if (out / 'result.json').exists():
        completed = json.loads((out / 'result.json').read_text())
        if completed['state'] in ('complete', 'fit_target_reached'):
            return completed
    state_path = out / 'latest.json'
    progress = json.loads(state_path.read_text()) if state_path.exists() else None
    checkpoint = out / progress['checkpoint'] if progress else None
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    model, processor = model_load(checkpoint / 'weights' if checkpoint else None, training=True)
    named = list(model.named_parameters())
    if not all(p.requires_grad and p.dtype == torch.float32 for _, p in named):
        raise RuntimeError('Every model parameter must train in FP32')
    optimizer = torch.optim.AdamW([
        {'params': [p for _, p in named if p.ndim > 1], 'weight_decay': 1e-4},
        {'params': [p for _, p in named if p.ndim <= 1], 'weight_decay': 0.}],
        lr=1e-5, betas=(.9, .98), fused=True)
    step, epoch, cursor = 0, 0, 0
    baseline, best_probe, stale, lr_scale = None, float('inf'), 0, 1.
    ranks = {'wer': [], 'cer': []}
    restored = None
    if checkpoint:
        if sha256(checkpoint / 'trainer.pt') != progress['trainer_sha256'] or sha256(checkpoint / 'weights/model.safetensors') != progress['weights_sha256']:
            raise RuntimeError('Recovery checkpoint hash differs')
        saved = torch.load(checkpoint / 'trainer.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(saved['optimizer'])
        step, epoch, cursor = saved['step'], saved['epoch'], saved['cursor']
        baseline, best_probe, stale, lr_scale, ranks = (saved[k] for k in ('baseline', 'best_probe', 'stale', 'lr_scale', 'ranks'))
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        restored = {'step': step, 'epoch': epoch, 'cursor': cursor, 'optimizer_states': len(optimizer.state),
                    'optimizer_step': min(float(v['step']) for v in optimizer.state.values()) if optimizer.state else 0}
        if step and (restored['optimizer_states'] != len(named) or restored['optimizer_step'] != step):
            raise RuntimeError('Incomplete optimizer restoration')
        del saved
        print(json.dumps({'event': 'resume_verified', **restored}), flush=True)
    started, initial_step = time.monotonic(), step
    last_eval = progress.get('last_eval') if progress else None

    def save(reason, retain=False):
        folder = out / f'checkpoint_{step:06d}'
        pending = out / f'checkpoint_{step:06d}.next'
        if not folder.exists():
            if pending.exists():
                shutil.rmtree(pending)
            pending.mkdir()
            model.save_pretrained(str(pending / 'weights'), max_shard_size='12GB')
            # Save original inference processor, rather than training's 60s limit.
            from transformers import AutoProcessor
            AutoProcessor.from_pretrained(str(MODEL), local_files_only=True).save_pretrained(str(pending / 'weights'))
            saved = {'step': step, 'epoch': epoch, 'cursor': cursor, 'baseline': baseline,
                     'best_probe': best_probe, 'stale': stale, 'lr_scale': lr_scale, 'ranks': ranks,
                     'optimizer': optimizer.state_dict(), 'python_rng': random.getstate(),
                     'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all()}
            torch.save(saved, pending / 'trainer.pt')
            pending.rename(folder)
        record = {'state': reason, 'step': step, 'epoch': epoch, 'cursor': cursor,
                  'target_steps': total_steps, 'max_epochs': max_epochs, 'checkpoint': folder.name,
                  'trainer_sha256': sha256(folder / 'trainer.pt'),
                  'weights_sha256': sha256(folder / 'weights/model.safetensors'),
                  'last_eval': last_eval, 'baseline': baseline, 'lr_scale': lr_scale,
                  'trainable_parameters': sum(p.numel() for _, p in named),
                  'total_parameters': sum(p.numel() for _, p in named),
                  'peak_gpu_gb': torch.cuda.max_memory_allocated() / 1e9,
                  'gpu': torch.cuda.get_device_name(), 'restore_evidence': restored,
                  'updated_utc': datetime.now(timezone.utc).isoformat()}
        write_json(out / 'latest.json', record)
        if retain:
            dest = out / f'candidate_{step:06d}'
            if not dest.exists():
                shutil.copytree(folder / 'weights', dest)
            write_json(dest / 'evaluation.json', last_eval or {'baseline': baseline})
        commit()
        generations = sorted(p for p in out.glob('checkpoint_*') if p.is_dir() and not p.name.endswith('.next'))
        for old in generations[:-2]:
            shutil.rmtree(old)
        commit()
        return record

    def evaluate(readers):
        nonlocal best_probe, stale, lr_scale, last_eval, ranks
        probe_loss = fit_loss(model, processor, probe, readers)
        heldout = fit_loss(model, processor, data['validation'], readers)
        dev = quick_dev(model, processor, 32 if smoke else 500)
        freeze_batchnorm(model)
        improved = probe_loss < best_probe - .0001
        stale = 0 if improved else stale + 1
        if improved:
            best_probe = probe_loss
        elif stale >= 4:
            lr_scale = max(.125, lr_scale / 2)
            stale = 0
        last_eval = {'step': step, 'epoch': epoch, 'train_probe_nll': probe_loss,
                     'heldout_nll': heldout, 'dev': dev, 'lr_scale': lr_scale}
        retained = improved or step == 0
        for metric in ('wer', 'cer'):
            item = {'step': step, 'value': dev[metric], 'checkpoint': f'candidate_{step:06d}'}
            selected = sorted(ranks[metric] + [item], key=lambda r: (r['value'], r['step']))[:5]
            retained |= item in selected
            ranks[metric] = selected
        write_json(out / 'rankings.json', ranks)
        write_json(out / f'eval_{step:06d}.json', last_eval)
        record = save('training', retained)
        if improved or step == 0:
            write_json(out / 'best_train.json', {'step': step, 'checkpoint': f'candidate_{step:06d}', 'train_probe_nll': probe_loss})
        commit()
        print(json.dumps({'event': 'evaluation', **last_eval}), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=8) as readers:
        if baseline is None:
            baseline = {'train_probe_nll': fit_loss(model, processor, probe, readers),
                        'heldout_nll': fit_loss(model, processor, data['validation'], readers)}
            evaluate(readers)
        # Initial baseline export is a one-time cost, not an every-update ETA cost.
        started = time.monotonic()
        model.train()
        freeze_batchnorm(model)
        reason = 'complete'
        while step < total_steps and epoch < max_epochs:
            current = plans[epoch if not smoke else 0]
            if cursor >= len(current):
                epoch += 1
                cursor = 0
                if epoch >= max_epochs and not smoke:
                    break
                current = plans[epoch if not smoke else 0]
            groups = current[cursor]
            weights = token_weights(groups, train_rows)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step + 1, total_steps, peak=1e-5, warmup=100, floor=.05) * lr_scale
            for group in optimizer.param_groups:
                group['lr'] = lr
            total_loss = 0.
            tick = time.monotonic()
            for group, weight in zip(groups, weights):
                inputs = collate(processor, [train_rows[i] for i in group], readers)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if smoke:
                        output = model(**inputs, use_cache=False)
                        loss = output.loss
                        expected = torch.nn.functional.cross_entropy(output.logits.float().reshape(-1, output.logits.shape[-1]), inputs['labels'].reshape(-1))
                        if not torch.allclose(loss.float(), expected, atol=1e-5, rtol=1e-5):
                            raise RuntimeError('Training loss differs from explicitly aligned CE')
                    else:
                        loss = loss_value(model, inputs)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                total_loss += float(loss.detach()) * weight
                (loss * weight).backward()
                if smoke:
                    del output, expected
                del inputs, loss
            norm = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1., error_if_nonfinite=True)
            if any(p.grad is None for _, p in named):
                raise RuntimeError('A full-training parameter did not receive a gradient')
            optimizer.step()
            step += 1
            cursor += 1
            if smoke and cursor == len(current) and step < total_steps:
                cursor = 0
            elapsed = time.monotonic() - started
            event = {'step': step, 'epoch': epoch, 'cursor': cursor, 'loss': total_loss, 'lr': lr,
                     'gradient_norm': float(norm), 'records': sum(map(len, groups)),
                     'update_seconds': time.monotonic() - tick,
                     'eta_seconds': (total_steps - step) * elapsed / (step - initial_step),
                     'peak_gpu_gb': torch.cuda.max_memory_allocated() / 1e9}
            lengths = [float(train_rows[i]['duration']) for group in groups for i in group]
            padded = sum(len(group) * max(float(train_rows[i]['duration']) for i in group) for group in groups)
            event['duration_bins'] = [sum(a < seconds <= b for seconds in lengths)
                                      for a, b in ((0, 3), (3, 8), (8, 20), (20, 60))]
            event['microbatch_sizes'] = list(map(len, groups))
            event['padding_efficiency'] = sum(lengths) / padded
            event['longest_seconds'] = max(lengths)
            with (out / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event) + '\n')
            if step <= 5 or step % 25 == 0:
                print(json.dumps(event), flush=True)
            epoch_end = cursor == len(current)
            if step % (2 if smoke else 250) == 0 or epoch_end or step == total_steps:
                evaluate(readers)
            elif step % 100 == 0:
                save('training')
            if epoch_end and not smoke and (epoch + 1) % 2 == 0:
                whole = fit_loss(model, processor, train_rows, readers)
                write_json(out / f'whole_train_epoch_{epoch + 1:02d}.json', {'step': step, 'epoch': epoch + 1, 'records': len(train_rows), 'token_nll': whole})
                commit()
                if whole <= .03:
                    reason = 'fit_target_reached'
                    break
            if (stop_after and step >= stop_after) or elapsed >= budget_seconds:
                result = save('time_slice')
                write_json(out / 'result.json', result)
                commit()
                return result
        result = save(reason)
        result['rankings'] = ranks
        write_json(out / 'result.json', result)
        commit()
        return result


def eval_folder(selection, limit):
    name_check(selection)
    return EVAL / selection / ("full" if not limit else f"sample_{limit}")


def checkpoint_for(selection):
    if selection == "baseline":
        return None
    name_check(selection)
    metric = "cer" if selection.endswith("_cer") else "wer"
    out = ROOT / "training" / (selection[:-4] if metric == "cer" else selection)
    ranks = json.loads((out / "rankings.json").read_text())
    candidate = min(ranks[metric], key=lambda x: (x["value"], x["step"]))
    checkpoint = out / candidate["checkpoint"]
    if not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError("Selected full-weight candidate is missing")
    return checkpoint


def decode(commit, selection="baseline", limit=32, batch_size=16):
    import torch
    import transformers
    if not 1 <= batch_size <= 64:
        raise ValueError("Decode batch size must be in 1..64")
    out = eval_folder(selection, limit)
    out.mkdir(parents=True, exist_ok=True)
    rows = official.manifest_rows(limit)
    items = official.segments(rows)
    checkpoint = checkpoint_for(selection)
    config = {"model": MODEL_ID, "revision": REVISION,
              "weights_sha256": json.loads((MODEL / "revision.json").read_text())["weights_sha256"],
              "finetuned_weights_sha256": sha256(checkpoint / "model.safetensors") if checkpoint else None,
              "manifest_sha256": official.SOURCE_SHA256, "records": len(rows),
              "language": "en", "punctuation": True, "dtype": "float32 master weights + bfloat16 autocast",
              "decoding": "greedy, native energy-boundary chunking + processor reassembly",
              "max_new_tokens": 512, "retry_max_new_tokens": 1000,
              "generation_cap_behavior": "retain final bounded hypothesis; flag unfinished chunks and original records",
              "transformers": transformers.__version__}
    config_path = out / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if any(previous.get(key) != value for key, value in config.items()
               if key != 'generation_cap_behavior' or key in previous):
            raise RuntimeError("Evaluation resume model/data/decoding identity differs")
        if 'generation_cap_behavior' not in previous:
            # The earlier strict worker saved only hypotheses that reached EOS.
            # Their text is unchanged; the new rule affects previously failed clips.
            write_json(out / 'bounded_generation_migration.json', {
                'previous_config': previous, 'new_config': config,
                'legacy_predictions': 'all previously saved hypotheses passed the strict EOS check'})
    write_json(config_path, config)
    log = out / "segments.jsonl"
    # A process interruption can leave an uncommitted partial last line.
    if log.exists():
        content = log.read_bytes()
        if content and not content.endswith(b"\n"):
            end = content.rfind(b"\n") + 1
            (out / f"interrupted_tail_{time.time_ns()}.txt").write_bytes(content[end:])
            log.write_bytes(content[:end])
    done = official.load_progress(log, {(r["id"], 0) for r in rows})
    pending = sorted((x for x in items if (x["id"], 0) not in done), key=lambda r: r["duration"])
    if not pending:
        commit()
        return {"state": "decoded", "records": len(rows)}
    history_path = out / 'execution_history.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    history.append({'worker_sha256': sha256(__file__), 'gpu': torch.cuda.get_device_name(),
                    'batch_size': batch_size, 'completed_at_start': len(done),
                    'started_utc': datetime.now(timezone.utc).isoformat()})
    write_json(history_path, history)
    commit()
    model, processor = model_load(checkpoint)
    model.eval()
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    started, initial, last_commit, retries = time.monotonic(), len(done), len(done), 0
    audio_seconds = 0.

    def predict(audios):
        nonlocal retries
        inputs = processor(audios, sampling_rate=16000, language="en", punctuation=True, return_tensors="pt")
        chunks = inputs.pop("audio_chunk_index")
        inputs = inputs.to("cuda", dtype=torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True)
            prompt = inputs["decoder_input_ids"].shape[1]
            unfinished = [i for i, sequence in enumerate(output) if not (sequence[prompt:] == model.config.eos_token_id).any()]
            if unfinished:
                retries += len(unfinished)
                output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=1000, use_cache=True)
            unfinished = [i for i, sequence in enumerate(output)
                          if not (sequence[prompt:] == model.config.eos_token_id).any()]
        texts = reassemble_english(processor.tokenizer.decode(output, skip_special_tokens=True), chunks)
        if len(texts) != len(audios) or any(not isinstance(t, str) for t in texts):
            raise RuntimeError("Decoded chunks do not match original recordings")
        return texts, capped_record_flags(chunks, unfinished, len(audios))

    with ThreadPoolExecutor(max_workers=8) as readers, log.open("a", encoding="utf-8") as stream:
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            audios = list(readers.map(official.read_audio, batch))
            try:
                texts, cap_flags = predict(audios)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                texts, cap_flags = [], []
                for audio in audios:
                    single_texts, single_caps = predict([audio])
                    texts.extend(single_texts)
                    cap_flags.extend(single_caps)
            audio_seconds += sum(r["duration"] for r in batch)
            for row, text, capped in zip(batch, texts, cap_flags):
                item = {"id": row["id"], "index": 0, "text": text.strip(), "generation_capped": capped}
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                done[(row["id"], 0)] = item
            if len(done) - last_commit >= 128 or len(done) == len(rows):
                stream.flush()
                os.fsync(stream.fileno())
                elapsed = time.monotonic() - started
                rate = (len(done) - initial) / elapsed
                status = {"state": "decoded" if len(done) == len(rows) else "decoding",
                          "completed_records": len(done), "total_records": len(rows),
                          "records_per_second": rate, "eta_seconds": (len(rows) - len(done)) / rate,
                          "inference_rtfx": audio_seconds / elapsed, "generation_retries": retries,
                          "generation_cap_records": sum(bool(x.get('generation_capped')) for x in done.values()),
                          "batch_size": batch_size, "gpu": torch.cuda.get_device_name(),
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                          "updated_utc": datetime.now(timezone.utc).isoformat()}
                write_json(out / "status.json", status)
                write_json(out / "decode_stats.json", status)
                commit()
                last_commit = len(done)
                print(json.dumps(status), flush=True)
    return status


def score(commit, selection="baseline", limit=32):
    """Run the repository's exact normalized dual-reference scorer on Modal CPU."""
    official.MODEL_ID = MODEL_ID
    official.OUT_ROOT = EVAL / name_check(selection)
    report = official.score(commit, limit=limit)
    out = eval_folder(selection, limit)
    capped = []
    for line in (out / 'segments.jsonl').open():
        row = json.loads(line)
        if row.get('generation_capped'):
            capped.append(row['id'])
    report['generation_cap_records'] = len(capped)
    report['generation_capped_ids'] = capped
    for name in ('decode_stats', 'execution_history'):
        path = out / f'{name}.json'
        if path.exists():
            report[name] = json.loads(path.read_text())
    write_json(out / 'results.json', report)
    commit()
    return report


def comparison(commit, selection="full_adamw_v1"):
    before = json.loads((eval_folder("baseline", 0) / "results.json").read_text())
    after = json.loads((eval_folder(selection, 0) / "results.json").read_text())
    if before["records"] != 47929 or after["records"] != 47929:
        raise RuntimeError("Both official full Dev scores required")
    for key in ("revision", "manifest_sha256", "language", "punctuation", "dtype", "decoding", "max_new_tokens", "retry_max_new_tokens", "generation_cap_behavior"):
        if before["config"][key] != after["config"][key]:
            raise RuntimeError("Before/after decoding protocols differ")
    result = {"state": "complete", "model": MODEL_ID, "selection": selection,
              "baseline": before, "finetuned": after,
              "wer_absolute_change": after["wer"] - before["wer"],
              "cer_absolute_change": after["cer"] - before["cer"],
              "relative_wer_reduction": (before["wer"] - after["wer"]) / before["wer"] if before["wer"] else None}
    write_json(ROOT / "comparison.json", result)
    commit()
    return result
