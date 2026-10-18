"""Audited data, sequence distillation and resumable causal CTC fitting.

Flat imports work in Modal; package imports work in repository tests. Teacher
predictions are optional auxiliary labels, never replacements for human labels.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import threading
import time

import torch

try:
    from .compact_ctc import CompactCTC, Config, TextCodec, ctc_loss, save_model
    from .moonshine_refinement_utils import update_plan, learning_rate
except ImportError:
    from compact_ctc import CompactCTC, Config, TextCodec, ctc_loss, save_model
    from moonshine_refinement_utils import update_plan, learning_rate

SEED = 20261016
TEACHER_SHA = "142e6a67d2e491f8a5c76c5cd50eb013731f38907293f6d13f058005d13d6413"


class GPUUtilization:
    """NVML samples include CPU waits between updates, rather than only kernel peaks."""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.samples = []
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.enabled:
            import pynvml
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(0).uuid))
            except pynvml.NVMLError:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            def sample():
                while not self.stop.is_set():
                    self.samples.append(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                    self.stop.wait(.25)
            self.thread = threading.Thread(target=sample, daemon=True)
            self.thread.start()
        return self

    def summary(self):
        values = self.samples.copy()
        recent = values[-120:]
        return {'gpu_utilization_samples': len(values),
                'gpu_utilization_mean_percent': sum(values) / len(values) if values else None,
                'gpu_utilization_recent_mean_percent': sum(recent) / len(recent) if recent else None}

    def __exit__(self, *args):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".next")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def read_rows(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream)) if str(path).endswith(".csv") else [json.loads(line) for line in stream]
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"Duplicate recording ID: {row['id']}")
        seen.add(row["id"])
    return rows


def clean_target(row):
    if "norm_text_with_disfluency" in row:
        text = row["norm_text_with_disfluency"]
    else:
        text = re.sub(r"^#dis\s*", "", row["text"].strip())
        text = re.sub(r"\[[^\]]*\]", " ", text)
        text = re.sub(r"\{\s*[A-Za-z]+:\s*([^{}]*)\}", r"\1", text)
        text = re.sub(r"\b\w+-(?=\s|$)", "", text)
    # Unknown-word markup is not a word to teach a character recognizer.
    if re.search(r"\bunk\b|[{}\[\]#]", text, re.I):
        return None
    return TextCodec.normalize(text)


def minimum_frames(target):
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def prepare(train_path, dev_path, heldout_path, output, stack=4, audio_root=None):
    """Exclude heldout student speakers and Dev; audit every source recording."""
    output = Path(output)
    train, dev, heldout = map(read_rows, (train_path, dev_path, heldout_path))
    dev_speakers = {r["speaker"] for r in dev}
    heldout_speakers = {r["speaker"] for r in heldout}
    if heldout_speakers & dev_speakers:
        raise ValueError("Heldout and Dev speakers overlap")
    dev_ids = {r["id"] for r in dev}
    codec = TextCodec()
    accepted, validation, rejected = [], [], {}
    for row in train:
        if row["speaker"] in dev_speakers or row["id"] in dev_ids:
            raise ValueError("Train/Dev leakage")
        if row["speaker"] in heldout_speakers:
            rejected["student_heldout_speaker"] = rejected.get("student_heldout_speaker", 0) + 1
            continue
        accepted.append(dict(row))
    validation = [dict(r) for r in heldout]
    output.mkdir(parents=True, exist_ok=True)
    split_reports = {}
    for split, rows in (("train", accepted), ("validation", validation)):
        kept, exclusions = [], {}
        for row in rows:
            seconds = float(row["duration"])
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid audio duration")
            text = clean_target(row)
            reason = "unknown_or_markup" if text is None else "empty_text" if not text else None
            if not reason:
                tokens = codec.encode(text)
                # Exact samples are checked again when collating real waveforms.
                frames = math.ceil(math.ceil(round(seconds * 16000) / 160) / stack)
                if minimum_frames(tokens) > frames:
                    reason = "ctc_unalignable"
            if reason:
                exclusions[reason] = exclusions.get(reason, 0) + 1
                continue
            path = Path(row["audio_filepath"])
            if audio_root is not None and not path.is_absolute():
                path = Path(audio_root) / path
            if not path.is_file():
                raise FileNotFoundError(path)
            kept.append({"id": row["id"], "speaker": row["speaker"], "audio_filepath": str(path),
                         "duration": seconds, "text": text, "tokens": tokens})
        if not kept:
            raise ValueError(f"Empty {split} split")
        pending = output / (split + ".jsonl.next")
        with pending.open("w") as stream:
            for row in kept:
                stream.write(json.dumps(row) + "\n")
        pending.replace(output / (split + ".jsonl"))
        split_reports[split] = {"records": len(kept), "speakers": len({r['speaker'] for r in kept}),
                                "hours": sum(r['duration'] for r in kept) / 3600,
                                "max_seconds": max(r['duration'] for r in kept),
                                "excluded": exclusions, "sha256": sha(output / (split + ".jsonl"))}
    report = {"source_records": len(train), "source_sha256": sha(train_path), "dev_sha256": sha(dev_path),
              "heldout_sha256": sha(heldout_path), "stack": stack, "excluded": rejected,
              "splits": split_reports, "train_dev_speaker_overlap": 0,
              "caveat": "Student-heldout speakers were seen by the already-fitted Cohere teacher; official Dev remains the ASR selection set"}
    write_json(output / "audit.json", report)
    return report


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def teacher_target(gold, prediction, capped, available_frames, max_cer=.3):
    """Conservative label gate; disagreement is not calibrated confidence."""
    normalized = TextCodec.normalize(prediction)
    tokens = TextCodec().encode(normalized)
    if capped or not tokens or minimum_frames(tokens) > available_frames:
        return None
    if edit_distance(gold, normalized) / max(1, len(gold)) > max_cer:
        return None
    return tokens


def teacher_identity(data, checkpoint):
    return {"weights_sha256": sha(Path(checkpoint) / "model.safetensors"), "train_sha256": sha(data),
            "source": "selected merged epoch 3", "worker_sha256": sha(__file__),
            "batch_policy": "duration sorted; 64 records / 1024 padded seconds; 32 native chunks; one CPU-prepared batch ahead"}


def teacher_prepare(processor, rows, readers):
    from cohere_lora_worker import official
    audio = list(readers.map(official.read_audio, [{'id': r['id'], 'path': r['audio_filepath'],
                        'duration': float(r['duration'])} for r in rows]))
    inputs = processor(audio, sampling_rate=16000, language='en', punctuation=True, return_tensors='pt')
    return inputs, inputs.pop('audio_chunk_index')


def teacher_decode(model, processor, inputs, chunks, count):
    """Same bounded native generation/reassembly as the verified Cohere worker."""
    import gc
    from cohere_lora_worker import to_gpu, reassemble_english
    prompt = inputs['decoder_input_ids'].shape[1]
    texts, capped = [''] * len(chunks), [False] * len(chunks)
    def generate(start, end):
        group = None
        try:
            group = to_gpu({k: v[start:end] for k, v in inputs.items()})
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                output = model.generate(**group, do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True)
            sequences = output.cpu().tolist()
            del output, group
            group = None
        except torch.cuda.OutOfMemoryError:
            del group; gc.collect(); torch.cuda.empty_cache()
            if end - start == 1:
                raise
            middle = (start + end) // 2
            generate(start, middle); generate(middle, end)
            return
        for index, sequence in enumerate(sequences, start):
            if model.config.eos_token_id not in sequence[prompt:]:
                one = to_gpu({k: v[index:index + 1] for k, v in inputs.items()})
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    retry = model.generate(**one, do_sample=False, num_beams=1, max_new_tokens=1000, use_cache=True)
                sequence = retry[0].cpu().tolist()
                del one, retry
            capped[index] = model.config.eos_token_id not in sequence[prompt:]
            texts[index] = processor.tokenizer.decode(sequence, skip_special_tokens=True)
    for start in range(0, len(chunks), 32):
        generate(start, min(start + 32, len(chunks)))
    merged = reassemble_english(texts, chunks)
    if len(merged) != count:
        raise RuntimeError('Teacher reassembly omitted recordings')
    flags = [any(capped[i] for i, (sample, _) in enumerate(chunks) if sample == index) for index in range(count)]
    return merged, flags


def generate_teacher(data, output, checkpoint, commit=lambda: None, limit=0, seconds=19*3600):
    """Reuse verified native chunk decoding; pin the actual selected merged weights."""
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    output, checkpoint = Path(output), Path(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    identity = teacher_identity(data, checkpoint)
    if identity["weights_sha256"] != TEACHER_SHA:
        raise ValueError("Teacher must be the verified selected merged epoch-3 checkpoint")
    marker = output / "identity.json"
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("Teacher prediction identity changed")
    write_json(marker, identity)
    path = output / "predictions.jsonl"
    done = {r["id"]: r for r in read_rows(path)} if path.exists() else {}
    all_rows = read_rows(data)
    if set(done) - {r['id'] for r in all_rows}:
        raise ValueError("Foreign teacher IDs")
    rows = sorted(all_rows, key=lambda r: hashlib.sha256(r['id'].encode()).digest())
    if limit:
        rows = rows[:limit]
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = CohereAsrForConditionalGeneration.from_pretrained(str(checkpoint), local_files_only=True,
                  dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    begin = time.monotonic()
    pending = sorted((r for r in rows if r['id'] not in done), key=lambda r: (r['duration'], r['id']))
    batches, batch = [], []
    for row in pending:
        longest = max([float(r['duration']) for r in batch] + [float(row['duration'])])
        if batch and (len(batch) >= 64 or (len(batch) + 1) * longest > 1024):
            batches.append(batch); batch = []
        batch.append(row)
    if batch:
        batches.append(batch)
    last_commit = len(done)
    telemetry = []
    with ThreadPoolExecutor(8) as readers, ThreadPoolExecutor(1) as prefetch, path.open("a") as stream, GPUUtilization() as utilization:
        future = prefetch.submit(teacher_prepare, processor, batches[0], readers) if batches else None
        for index, batch in enumerate(batches):
            wait_started = time.monotonic()
            inputs, chunks = future.result()
            data_wait = time.monotonic() - wait_started
            future = prefetch.submit(teacher_prepare, processor, batches[index + 1], readers) if index + 1 < len(batches) else None
            decode_started = time.monotonic()
            predictions, caps = teacher_decode(model, processor, inputs, chunks, len(batch))
            gpu_seconds = time.monotonic() - decode_started
            event = {'batch_records': len(batch), 'native_chunks': len(chunks), 'data_wait_seconds': data_wait,
                     'decode_seconds': gpu_seconds,
                     'audio_seconds_per_compute_second': sum(r['duration'] for r in batch) / gpu_seconds,
                     'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
            event.update(utilization.summary())
            try:
                event['gpu_utilization_percent'] = torch.cuda.utilization()
            except (ImportError, RuntimeError):
                event['gpu_utilization_percent'] = None
            telemetry.append(event)
            for row, prediction, cap in zip(batch, predictions, caps):
                record = {"id": row["id"], "text": prediction, "generation_capped": cap}
                stream.write(json.dumps(record) + "\n")
                done[row["id"]] = record
            stream.flush()
            if len(done) - last_commit >= 64:
                write_json(output / 'live.json', {'completed': len(done), 'required': len(all_rows),
                           'last_batch': event, 'elapsed_seconds': time.monotonic() - begin})
                commit()
                last_commit = len(done)
            if time.monotonic() - begin >= seconds:
                break
    report = {"completed": len(done), "required": len(all_rows), "complete": len(done) == len(all_rows),
              "prediction_sha256": sha(path), "identity": identity, "batches": telemetry}
    write_json(output / "progress.json", report); commit()
    return report


def read_audio(row):
    import soundfile as sf
    audio, rate = sf.read(row["audio_filepath"], dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio):
        raise ValueError("Expected nonempty 16 kHz mono WAV")
    if not torch.isfinite(torch.from_numpy(audio)).all() or abs(len(audio)/rate - float(row['duration'])) > .025:
        raise ValueError("Invalid audio or manifest duration mismatch")
    return torch.from_numpy(audio)


def batch_features(model, rows, device, readers, cache=None):
    if cache is not None:
        features = [cache[r['id']] for r in rows]
        lengths = torch.tensor([len(x) for x in features], device=device)
        return torch.nn.utils.rnn.pad_sequence(features, batch_first=True).to(device, non_blocking=True), lengths
    audio = list(readers.map(read_audio, rows))
    with torch.no_grad():
        features = [model.frontend(wav.to(device)) for wav in audio]
    lengths = torch.tensor([len(x) for x in features], device=device)
    return torch.nn.utils.rnn.pad_sequence(features, batch_first=True), lengths


def validation_loss(model, rows, device, readers, cache=None):
    model.eval()
    loss = 0.
    with torch.inference_mode():
        for row in rows:
            features, lengths = batch_features(model, [row], device, readers, cache)
            logits, lengths = model(features, lengths)
            loss += float(ctc_loss(logits, lengths, [row['tokens']]))
    model.train()
    return loss / len(rows)


def fit(data, output, config=None, epochs=40, max_updates=0, teacher_weight=.2,
        teacher_warmup=2000, peak_lr=1e-3, commit=lambda: None, seconds=19*3600,
        device="cuda", checkpoint_every=100, eval_every=500, policy=None, feature_cache=None,
        warmup_updates=2000, decay_updates=None):
    """Each eligible utterance once/epoch; recover model, optimizer, cursor and RNG."""
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = config or Config(width=128)
    if epochs < 1 or max_updates < 0 or not 0 <= teacher_weight < 1:
        raise ValueError("Invalid training schedule")
    rows, heldout = read_rows(data / "train.jsonl"), read_rows(data / "validation.jsonl")
    audit = json.loads((data / 'audit.json').read_text())
    if audit['stack'] != config.stack:
        raise ValueError("Training subsampling differs from the audit")
    for split in ('train', 'validation'):
        if sha(data / (split + '.jsonl')) != audit['splits'][split]['sha256']:
            raise ValueError("Audited data changed")
    predictions = data / "teacher/predictions.jsonl"
    teachers = {}
    if teacher_weight:
        progress = json.loads((data / "teacher/progress.json").read_text())
        if not progress['complete'] or sha(predictions) != progress['prediction_sha256']:
            raise ValueError("Distillation requires a complete, hash-verified teacher pass")
        if (progress['identity']['train_sha256'] != sha(data / 'train.jsonl')
                or progress['identity']['weights_sha256'] != TEACHER_SHA):
            raise ValueError("Teacher weights or training manifest differ")
        teachers = {r['id']: r for r in read_rows(predictions)}
        if set(teachers) != {r['id'] for r in rows}:
            raise ValueError("Teacher coverage differs from student training IDs")
    policy = policy or {"max_items": 32, "padded_seconds": 256, "attention_cost": 40000, "accumulation": 4}
    identity = {"config": asdict(config), "audit_sha256": sha(data / 'audit.json'),
                "teacher_sha256": sha(predictions) if teacher_weight else None,
                "worker_sha256": sha(__file__), "model_code_sha256": sha(Path(__file__).with_name('compact_ctc.py')),
                "epochs": epochs, "max_updates": max_updates, "teacher_weight": teacher_weight,
                "teacher_warmup": teacher_warmup, "peak_lr": peak_lr, "policy": policy,
                "warmup_updates": warmup_updates, "decay_updates": decay_updates,
                "torch": torch.__version__, "seed": SEED}
    marker = output / "config.json"
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("Changed training identity; use a new run directory")
    write_json(marker, identity)
    random.seed(SEED); torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    model = CompactCTC(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(.9, .98), weight_decay=.01,
                                 fused=device == 'cuda')
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    step, epoch, cursor, best = 0, 0, 0, float('inf')
    recovery = output / "recovery.pt"
    if recovery.exists():
        saved = torch.load(recovery, map_location=device, weights_only=False)
        if saved['identity'] != identity:
            raise ValueError("Recovery identity differs")
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        step, epoch, cursor, best = saved['step'], saved['epoch'], saved['cursor'], saved['best']
        random.setstate(saved['python_rng']); torch.set_rng_state(saved['torch_rng'].cpu())
        if device == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    plans = [update_plan(rows, SEED + e, **policy) for e in range(epochs)]
    total = min(sum(map(len, plans)), max_updates) if max_updates else sum(map(len, plans))
    def save():
        pending = output / 'recovery.pt.next'
        torch.save({'identity': identity, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'step': step, 'epoch': epoch, 'cursor': cursor, 'best': best,
                    'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if device == 'cuda' else []}, pending)
        pending.replace(recovery)
        save_model(output / 'latest.pt.next', model)
        (output / 'latest.pt.next').replace(output / 'latest.pt')
        commit()
    model.train()
    started = time.monotonic()
    with ThreadPoolExecutor(4) as readers, (output / 'events.jsonl').open('a') as events, GPUUtilization(device == 'cuda') as utilization:
        while epoch < epochs and step < total:
            if cursor >= len(plans[epoch]):
                epoch += 1; cursor = 0
                continue
            update = plans[epoch][cursor]
            update_started = time.monotonic()
            count = sum(map(len, update))
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step + 1, decay_updates or total, peak=peak_lr, warmup=warmup_updates)
            for group in optimizer.param_groups:
                group['lr'] = lr
            loss_value, used = 0., 0
            for indices in update:
                batch = [rows[i] for i in indices]
                features, lengths = batch_features(model, batch, device, readers, feature_cache)
                # FP32 CTC/weights; BF16 encoder computation on GPU.
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    logits, lengths = model(features, lengths, augment=True)
                loss = ctc_loss(logits, lengths, [r['tokens'] for r in batch])
                selected, targets = [], []
                if teacher_weight and step >= teacher_warmup:
                    for i, row in enumerate(batch):
                        prediction = teachers[row['id']]
                        target = teacher_target(row['text'], prediction['text'], prediction['generation_capped'], int(lengths[i]))
                        if target:
                            selected.append(i); targets.append(target)
                    if selected:
                        # Sum auxiliary losses per eligible recording; human loss
                        # remains present for every recording, including rejections.
                        aux = ctc_loss(logits[selected], lengths[selected], targets)
                        loss = loss + teacher_weight * aux * len(selected) / len(batch)
                        used += len(selected)
                loss = loss * len(batch) / count
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite CTC loss")
                loss.backward(); loss_value += float(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); step += 1; cursor += 1
            event = {'step': step, 'epoch': epoch, 'cursor': cursor, 'loss': loss_value,
                     'lr': lr, 'gradient_norm': float(norm), 'records': count, 'teacher_targets_used': used}
            if device == 'cuda':
                torch.cuda.synchronize()
                event['peak_allocated_gb'] = torch.cuda.max_memory_allocated() / 1e9
                if step % 25 == 0:
                    try:
                        event['gpu_utilization_percent'] = torch.cuda.utilization()
                    except (ImportError, RuntimeError):
                        event['gpu_utilization_percent'] = None
            event['update_seconds'] = time.monotonic() - update_started
            event['audio_seconds_per_compute_second'] = sum(rows[i]['duration'] for g in update for i in g) / event['update_seconds']
            if step % 25 == 0:
                event.update(utilization.summary())
            if step % eval_every == 0 or step == total:
                event['heldout_ctc'] = validation_loss(model, heldout, device, readers, feature_cache)
                if event['heldout_ctc'] < best:
                    best = event['heldout_ctc']
                    save_model(output / 'best_heldout.pt.next', model)
                    (output / 'best_heldout.pt.next').replace(output / 'best_heldout.pt')
            events.write(json.dumps(event) + '\n'); events.flush()
            if step % checkpoint_every == 0 or step == total or time.monotonic() - started >= seconds:
                save()
                write_json(output / 'progress.json', {**event, 'target_updates': total,
                           'complete': step >= total, 'full_epochs_complete': epoch + (cursor == len(plans[epoch])),
                           'elapsed_this_slice_seconds': time.monotonic() - started})
                commit()
            if time.monotonic() - started >= seconds:
                break
    return json.loads((output / 'progress.json').read_text())


def cache_features(rows, config):
    """Cache only the bounded comparison corpus, never assume all Train fits RAM."""
    frontend = CompactCTC(Config(width=16, heads=2, layers=1, mels=config.mels)).frontend
    def extract(row):
        with torch.inference_mode():
            return row['id'], frontend(read_audio(row)).clone()
    with ThreadPoolExecutor(4) as readers:
        return dict(readers.map(extract, rows))


def benchmark_gpu_policies(rows, cache, config):
    """Actual forward/backward updates, including long clips; choose measured throughput."""
    import gc
    reports = []
    candidates = [(64, 512, 80000), (128, 1024, 160000), (256, 1024, 160000)]
    for items, padded, attention in candidates:
        policy = {'max_items': items, 'padded_seconds': padded,
                  'attention_cost': attention, 'accumulation': 1}
        model = CompactCTC(config).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        plan = update_plan(rows, SEED, **policy)
        # Ensure the longest utterance fits in addition to representative batches.
        longest = max(range(len(rows)), key=lambda i: rows[i]['duration'])
        groups = [p[0] for p in plan[:6]] + [[longest]]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        elapsed, audio_seconds = 0., 0.
        try:
            for index, group in enumerate([groups[0], *groups]):
                batch = [rows[i] for i in group]
                features, lengths = batch_features(model, batch, 'cuda', None, cache)
                torch.cuda.synchronize(); started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, lengths = model(features, lengths, augment=True)
                loss = ctc_loss(logits, lengths, [r['tokens'] for r in batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); torch.cuda.synchronize()
                if index:
                    elapsed += time.monotonic() - started
                    audio_seconds += sum(r['duration'] for r in batch)
            peak = torch.cuda.max_memory_allocated() / 1e9
            reports.append({'policy': policy, 'audio_seconds_per_compute_second': audio_seconds / elapsed,
                            'peak_allocated_gb': peak, 'seconds': elapsed,
                            'safe': peak < .85 * torch.cuda.get_device_properties(0).total_memory / 1e9})
        except torch.cuda.OutOfMemoryError:
            reports.append({'policy': policy, 'safe': False, 'error': 'out_of_memory'})
        finally:
            del model, optimizer
            if 'loss' in locals():
                del loss
            if 'logits' in locals():
                del logits
            if 'features' in locals():
                del features
            gc.collect(); torch.cuda.empty_cache()
    safe = [r for r in reports if r['safe']]
    if not safe:
        raise RuntimeError('No safe GPU batch policy')
    best = max(safe, key=lambda r: r['audio_seconds_per_compute_second'])
    return {'candidates': reports, 'selected': best, 'config': asdict(config)}
