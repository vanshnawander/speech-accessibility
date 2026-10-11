"""Full-weight Moonshine Streaming Medium adaptation on SAPC2 Train."""
from __future__ import annotations

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent


from concurrent.futures import ThreadPoolExecutor
from collections import deque
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import wave

MODEL = Path("/moonshine/moonshine-streaming-med")
DATA = Path("/runs/main")
OUT = Path("/runs/experiments/moonshine_streaming_medium_full_b96_prefetch_v3")
DEV = Path("/source/SAPC2-train-dev/manifest/Dev.csv")


def digest(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_audio(path):
    """Read normalized float32 samples from a validated 16 kHz mono PCM16 training WAV."""
    import numpy as np
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise RuntimeError(f"Invalid WAV header: {path}")
        frames = stream.getnframes()
        audio = np.frombuffer(stream.readframes(frames), dtype="<i2")
    if len(audio) != frames:
        raise RuntimeError(f"Truncated WAV: {path}")
    return audio.astype(np.float32) / 32768.0


def rows(name, tokenizer, smoke=False):
    """Load the prepared split, tokenize labels, and apply Moonshine duration and target-length filters."""
    path = DATA / f"finetuning_data/{name}.jsonl"
    result = []
    for line in path.open():
        row = json.loads(line)
        # The tokenizer adds BOS by default but not EOS. The model shifts labels
        # right and inserts BOS itself, so labels must contain neither duplicate
        # BOS nor padding IDs, and must explicitly end with EOS.
        ids = tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if 0 < len(ids) <= 127 and 0.5 <= float(row["duration"]) <= 12:
            result.append({**row, "tokens": ids + [tokenizer.eos_token_id]})
    if smoke:
        return result[:192] if name == "train" else result[:32]
    return result


def dev_rows(smoke=False):
    """Read the fixed 200-record Dev sample, or its small smoke subset, and resolve prepared audio paths."""
    sample = DATA / "quick_dev_results/dev_200.csv"
    with sample.open(newline="") as stream:
        result = list(csv.DictReader(stream))
    if len(result) != 200 or len({r["id"] for r in result}) != 200:
        raise RuntimeError("Fixed 200-file Dev sample changed")
    return result[:4] if smoke else result


def batches(rows_, max_items=8, max_padded_seconds=64,
            max_attention_cost=5000, seed=42):
    """Create deterministic shuffled duration groups within item, padding, and encoder-attention cost limits."""
    rng = random.Random(seed)
    ordered = list(rows_)
    rng.shuffle(ordered)
    result = []
    for start in range(0, len(ordered), 256):
        bucket = sorted(ordered[start:start + 256], key=lambda r: float(r["duration"]))
        current = []
        for row in bucket:
            new_max = max([float(r["duration"]) for r in current] + [float(row["duration"])])
            if current and (len(current) >= max_items or
                            (len(current) + 1) * new_max > max_padded_seconds or
                            (len(current) + 1) * new_max * new_max > max_attention_cost):
                result.append(current)
                current = []
            current.append(row)
        if current:
            result.append(current)
    rng.shuffle(result)
    return result


def load_batch_audio(batch, pool):
    """Read a batch concurrently with the supplied executor to overlap volume I/O and GPU work."""
    return list(pool.map(read_audio, (r["audio_filepath"] for r in batch)))


def collate(processor, batch, pool, audio=None):
    """Prepare CUDA BF16 inputs and padded target labels, optionally reusing prefetched audio."""
    import torch
    if audio is None:
        audio = load_batch_audio(batch, pool)
    inputs = processor(audio, sampling_rate=16000, padding=True,
                       return_tensors="pt")
    width = max(len(r["tokens"]) for r in batch)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, row in enumerate(batch):
        labels[i, :len(row["tokens"])] = torch.tensor(row["tokens"], dtype=torch.long)
    return inputs.to("cuda"), labels.to("cuda")


def validation_loss(model, processor, validation):
    """Evaluate mean heldout training-split loss without changing model weights."""
    import torch
    model.eval()
    losses = []
    with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for batch in batches(validation, max_items=8, max_padded_seconds=64):
            inputs, labels = collate(processor, batch, pool)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels, use_cache=False).loss
            losses.append((float(loss), len(batch)))
    score = sum(value * n for value, n in losses) / sum(n for _, n in losses)
    if not math.isfinite(score):
        raise RuntimeError("Nonfinite validation loss")
    return score


def dev_score(model, processor, selected):
    """Decode fixed Dev rows and aggregate quick normalized dual-reference WER/CER."""
    import torch
    import quick_dev_eval as quick
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text

    normalizer = EnglishTextNormalizer()
    totals = [0, 0, 0, 0]
    empties = 0
    model.eval()
    with torch.inference_mode():
        for row in selected:
            audio = read_audio(Path("/prepared") / row["audio_filepath"])
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
            # A long enough, duration-derived cap avoids accidental decoder loops.
            limit = max(24, min(192, math.ceil(len(audio) / 16000 * 10) + 16))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(**inputs, max_new_tokens=limit)
            text = processor.decode(generated[0], skip_special_tokens=True).strip()
            empties += not bool(text)
            refs = [normalizer.norm(row["text"], apply_markup=True,
                                    remove_parentheses=flag) for flag in (False, True)]
            hypothesis = normalize_text(text)
            we, wn = quick.score_pair(hypothesis, refs)
            ce, cn = quick.score_pair(hypothesis, refs, chars=True)
            totals = [x + y for x, y in zip(totals, (we, wn, ce, cn))]
    return {"records": len(selected), "wer": totals[0] / totals[1],
            "cer": totals[2] / totals[3], "empty_outputs": empties,
            "scoring": "quick dual-reference Dev sample, not official sclite"}


def lr_at(step, total, maximum=2e-5, warmup=500):
    """Compute linear warmup followed by the configured cosine learning-rate decay."""
    if step <= warmup:
        return maximum * step / warmup
    fraction = min(1.0, (step - warmup) / max(1, total - warmup))
    return maximum * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)


def save_model(model, location, tokenizer_source=MODEL):
    """Publish a safetensors checkpoint atomically and copy its tokenizer and processor configuration."""
    pending = location.with_name(location.name + ".pending")
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    model.save_pretrained(str(pending), safe_serialization=True)
    for name in ("preprocessor_config.json", "processor_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tokenizer_source / name, pending / name)
    if location.exists():
        shutil.rmtree(location)
    pending.rename(location)


def train(commit, smoke=False, max_updates=10000, batch_size=8, accumulation=4):
    """Train or resume full Moonshine weights on the mounted Modal data volumes.

    Args:
        commit: Callback that persists checkpoint and progress files to Modal.
        smoke: Run the bounded smoke configuration instead of production data.
        max_updates: Maximum optimizer updates for this run configuration.
        batch_size: Maximum records per microbatch; duration and attention cost
            limits may produce smaller batches.
        accumulation: Number of microbatches accumulated per optimizer update.

    Returns:
        The completed or resumed run report with checkpoint and Dev metrics.

    Existing checkpoints restore optimizer and RNG state. The run directory
    records configuration, cosine scheduling, validation, and resumable progress.
    """
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected Modal L40S GPU")
    torch.manual_seed(42)
    torch.set_num_threads(12)
    stage = json.loads((MODEL / "stage_report.json").read_text())
    for name, expected in stage["sha256"].items():
        if digest(MODEL / name) != expected:
            raise RuntimeError(f"Model hash mismatch: {name}")
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        str(MODEL), local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    train_data = rows("train", processor.tokenizer, smoke)
    heldout = rows("validation", processor.tokenizer, smoke)
    dev = dev_rows(smoke)
    microbatches = batches(train_data, max_items=batch_size,
                           max_padded_seconds=8 * batch_size)
    groups = [microbatches[i:i + accumulation]
              for i in range(0, len(microbatches), accumulation)]
    total_updates = min(max_updates, len(groups))
    if not smoke and total_updates < len(groups):
        raise RuntimeError(f"Update cap would omit training data: {total_updates}/{len(groups)} batches")
    location = OUT / (f"smoke_b{batch_size}_a{accumulation}" if smoke else "main")
    config = {"checkpoint_sha256": stage["sha256"]["model.safetensors"],
              "train_manifest_sha256": digest(DATA / "finetuning_data/train.jsonl"),
              "validation_manifest_sha256": digest(DATA / "finetuning_data/validation.jsonl"),
              "dev_manifest_sha256": digest(DATA / "quick_dev_results/dev_200.csv"),
              "train_records": len(train_data), "validation_records": len(heldout),
              "dev_records": len(dev), "full_parameter_count": sum(p.numel() for p in model.parameters()),
              "batch_size": batch_size, "gradient_accumulation": accumulation,
              "optimizer": "fused AdamW", "peak_lr": 2e-5, "weight_decay": 0.01,
              "warmup_updates": min(500, max(1, total_updates // 10)),
              "total_updates": total_updates, "gpu": torch.cuda.get_device_name(),
              "precision": "FP32 weights and optimizer, BF16 autocast",
              "checkpoint_every": 500, "dev_every": 1000,
              "max_padded_audio_seconds": 8 * batch_size,
              "max_attention_cost_batch_seconds_squared": 5000}
    location.mkdir(parents=True, exist_ok=True)
    config_path = location / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Resume configuration changed")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5,
                                  betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    latest = location / "latest"
    start_step = 0
    top = []
    bad_evals = 0
    if (latest / "trainer.pt").is_file():
        state = torch.load(latest / "trainer.pt", map_location="cpu", weights_only=False)
        start_step = int(state["step"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        top = state["top"]
        bad_evals = state["bad_evals"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    if start_step >= total_updates and (location / "result.json").is_file():
        return json.loads((location / "result.json").read_text())
    baseline_path = location / "baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = {"heldout_loss": validation_loss(model, processor, heldout),
                    "dev": dev_score(model, processor, dev)}
        baseline_path.write_text(json.dumps(baseline, indent=2) + "\n")
        commit()
    print(json.dumps({"event": "ready", "start_step": start_step,
                      "baseline": baseline, "config": config}), flush=True)
    if smoke:
        total_updates = min(2, total_updates)
    started = time.monotonic()
    pending_batches = [batch for group in groups[start_step:total_updates] for batch in group]
    with ThreadPoolExecutor(max_workers=12) as pool, ThreadPoolExecutor(max_workers=3) as prefetch:
        queued = deque()
        submit_index = 0
        for _ in range(min(3, len(pending_batches))):
            queued.append(prefetch.submit(load_batch_audio, pending_batches[submit_index], pool))
            submit_index += 1
        for step in range(start_step + 1, total_updates + 1):
            step_started = time.monotonic()
            data_seconds = 0.0
            model.train()
            optimizer.zero_grad(set_to_none=True)
            warmup = config["warmup_updates"]
            lr = lr_at(step, config["total_updates"], warmup=warmup)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            group = groups[step - 1]
            total_records = sum(len(batch) for batch in group)
            audio_seconds = sum(float(row["duration"]) for batch in group for row in batch)
            weighted_loss = 0.0
            for batch in group:
                data_started = time.monotonic()
                audio = queued.popleft().result()
                if submit_index < len(pending_batches):
                    queued.append(prefetch.submit(load_batch_audio,
                                                   pending_batches[submit_index], pool))
                    submit_index += 1
                inputs, labels = collate(processor, batch, pool, audio=audio)
                data_seconds += time.monotonic() - data_started
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**inputs, labels=labels, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite train loss at step {step}")
                weight = len(batch) / total_records
                (loss * weight).backward()
                weighted_loss += float(loss.detach()) * weight
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                        error_if_nonfinite=True)
            optimizer.step()
            if step <= 3 or step % 25 == 0 or step == total_updates:
                torch.cuda.synchronize()
                step_seconds = time.monotonic() - step_started
                elapsed = time.monotonic() - started
                event = {"step": step, "train_loss": weighted_loss,
                         "grad_norm": float(grad_norm), "lr": lr,
                         "step_seconds": step_seconds, "data_seconds": data_seconds,
                         "compute_seconds": max(0.0, step_seconds - data_seconds),
                         "records": total_records, "audio_seconds": audio_seconds,
                         "audio_seconds_per_wall_second": audio_seconds / step_seconds,
                         "elapsed_seconds": elapsed,
                         "eta_seconds": (total_updates - step) * elapsed / max(1, step - start_step),
                         "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
                with (location / "events.jsonl").open("a") as stream:
                    stream.write(json.dumps(event) + "\n")
                print(json.dumps(event), flush=True)
            if smoke:
                continue
            if step % 500 == 0 or step == total_updates:
                heldout_loss = validation_loss(model, processor, heldout)
                best = not top or heldout_loss < min(item["loss"] for item in top)
                bad_evals = 0 if best else bad_evals + 1
                score = dev_score(model, processor, dev) if step % 1000 == 0 or step == total_updates else None
                qualifies = len(top) < 5 or heldout_loss < max(item["loss"] for item in top)
                if qualifies:
                    dest = location / f"best_step_{step:06d}"
                    save_model(model, dest)
                    top.append({"step": step, "loss": heldout_loss, "dir": dest.name})
                    top.sort(key=lambda item: item["loss"])
                    for item in top[5:]:
                        shutil.rmtree(location / item["dir"])
                    top = top[:5]
                report = {"step": step, "heldout_loss": heldout_loss,
                          "dev": score, "top_checkpoints": top,
                          "bad_evals": bad_evals}
                (location / f"eval_{step:06d}.json").write_text(json.dumps(report, indent=2) + "\n")
                # One resumable training state, plus up to five selected models.
                pending = location / "latest_pending"
                pending.mkdir(exist_ok=True)
                torch.save({"step": step, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "top": top,
                            "bad_evals": bad_evals, "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state()}, pending / "trainer.pt")
                if latest.exists():
                    shutil.rmtree(latest)
                pending.rename(latest)
                commit()
                print(json.dumps({"event": "validation", **report}), flush=True)
                if bad_evals >= 4 and step >= 2000:
                    print(json.dumps({"event": "early_stop", "step": step}), flush=True)
                    break
    if smoke:
        summary = {"smoke": True, "completed_steps": total_updates,
                   "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        (location / "smoke_result.json").write_text(json.dumps(summary, indent=2) + "\n")
        commit()
        return summary
    final = {"completed_steps": step, "baseline": baseline,
             "best": top[0] if top else None, "top_checkpoints": top,
             "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    (location / "result.json").write_text(json.dumps(final, indent=2) + "\n")
    commit()
    return final
