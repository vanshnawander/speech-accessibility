"""Continue the completed Moonshine epoch from its exact model/optimizer state.

The first experiment is immutable. This run keeps its own resumable state and
retains the best original Dev checkpoint as a candidate during later epochs.
"""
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


from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

import moonshine_streaming_train_worker as base

SOURCE = base.OUT / "main"
OUT = base.OUT / "continued_from_step_004449"
FIRST_EPOCH_STEPS = 4449
EXTRA_EPOCHS = 8
EVAL_EVERY = 500
PATIENCE = 4
MIN_WER_IMPROVEMENT = 0.001  # Absolute WER fraction, or 0.1 percentage point.
PEAK_LR = 8e-6
WARMUP = 200


def continued_lr(step: int, end_step: int) -> float:
    """Warm from the old 2e-6 floor, then cosine decay to 8e-7."""
    import math

    offset = step - FIRST_EPOCH_STEPS
    if offset <= WARMUP:
        return 2e-6 + (PEAK_LR - 2e-6) * offset / WARMUP
    fraction = min(1.0, (offset - WARMUP) / max(1, end_step - FIRST_EPOCH_STEPS - WARMUP))
    return PEAK_LR * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)


def atomic_copytree(source: Path, destination: Path) -> None:
    """Copy a checkpoint to a temporary sibling directory before replacing its destination."""
    pending = destination.with_name(destination.name + ".pending")
    if pending.exists():
        shutil.rmtree(pending)
    shutil.copytree(source, pending)
    pending.rename(destination)


def train(commit, smoke: bool = False):
    """Resume model, optimizer, and RNG state from the first epoch; retain top checkpoints until Dev early stopping."""
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected Modal L40S GPU")
    torch.manual_seed(42)
    torch.set_num_threads(12)

    source_config = json.loads((SOURCE / "config.json").read_text())
    if source_config["batch_size"] != 96 or source_config["gradient_accumulation"] != 1:
        raise RuntimeError("Original checkpoint has unexpected batch configuration")
    if source_config["total_updates"] != FIRST_EPOCH_STEPS:
        raise RuntimeError("Original epoch length changed")
    for name, path in (("train_manifest_sha256", base.DATA / "finetuning_data/train.jsonl"),
                       ("validation_manifest_sha256", base.DATA / "finetuning_data/validation.jsonl"),
                       ("dev_manifest_sha256", base.DATA / "quick_dev_results/dev_200.csv")):
        if base.digest(path) != source_config[name]:
            raise RuntimeError(f"Manifest changed: {name}")
    stage = json.loads((base.MODEL / "stage_report.json").read_text())
    if stage["sha256"]["model.safetensors"] != source_config["checkpoint_sha256"]:
        raise RuntimeError("Pretrained model stage changed")

    processor = AutoProcessor.from_pretrained(str(base.MODEL), local_files_only=True)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        str(base.MODEL), local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    train_data = base.rows("train", processor.tokenizer)
    heldout = base.rows("validation", processor.tokenizer)
    dev = base.dev_rows()
    first = base.batches(train_data, max_items=96, max_padded_seconds=768, seed=42)
    if len(first) != FIRST_EPOCH_STEPS:
        raise RuntimeError(f"Original batch count changed: {len(first)}")
    epochs = [first]
    for number in range(1, EXTRA_EPOCHS + 1):
        epochs.append(base.batches(train_data, max_items=96,
                                   max_padded_seconds=768, seed=42 + number))
    boundaries = []
    for epoch in epochs:
        boundaries.append((boundaries[-1] if boundaries else 0) + len(epoch))
    groups = [group for epoch in epochs for group in epoch]
    total_updates = len(groups)

    location = OUT / ("smoke" if smoke else "main")
    location.mkdir(parents=True, exist_ok=True)
    config = {"source": str(SOURCE), "source_step": FIRST_EPOCH_STEPS,
              "source_checkpoint": "latest/trainer.pt", "extra_epochs": EXTRA_EPOCHS,
              "epoch_steps": [len(x) for x in epochs], "total_updates": total_updates,
              "train_manifest_sha256": source_config["train_manifest_sha256"],
              "dev_manifest_sha256": source_config["dev_manifest_sha256"],
              "batch_size": 96, "optimizer": "resumed fused AdamW",
              "peak_lr": PEAK_LR, "warmup_updates": WARMUP,
              "scheduler": "continuation cosine", "eval_every": EVAL_EVERY,
              "early_stop_patience": PATIENCE,
              "min_absolute_wer_improvement": MIN_WER_IMPROVEMENT,
              "checkpoint_selection": "lowest fixed Dev200 WER",
              "gpu": torch.cuda.get_device_name()}
    config_path = location / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Continuation configuration changed")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR,
                                  betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    latest = location / "latest"
    if (location / "result.json").is_file():
        return json.loads((location / "result.json").read_text())
    if (latest / "trainer.pt").is_file():
        state = torch.load(latest / "trainer.pt", map_location="cpu", weights_only=False)
    else:
        state = torch.load(SOURCE / "latest/trainer.pt", map_location="cpu", weights_only=False)
        if int(state["step"]) != FIRST_EPOCH_STEPS:
            raise RuntimeError("Source trainer state is not the completed first epoch")
        source_4000 = json.loads((SOURCE / "eval_004000.json").read_text())
        source_4449 = json.loads((SOURCE / "eval_004449.json").read_text())
        if not source_4000["dev"] or not source_4449["dev"]:
            raise RuntimeError("Original Dev scores are missing")
        candidates = []
        for report in (source_4000, source_4449):
            step = report["step"]
            name = f"best_step_{step:06d}"
            atomic_copytree(SOURCE / name, location / name)
            candidates.append({"step": step, "wer": report["dev"]["wer"],
                               "cer": report["dev"]["cer"],
                               "heldout_loss": report["heldout_loss"], "dir": name})
        candidates.sort(key=lambda item: item["wer"])
        state["top"] = candidates
        state["bad_evals"] = 0
        (location / "baseline.json").write_text(json.dumps({
            "source_step_4000": source_4000, "source_step_4449": source_4449}, indent=2) + "\n")
        commit()
    step = int(state["step"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    top = state["top"]
    bad_evals = int(state["bad_evals"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    if step < FIRST_EPOCH_STEPS or step >= total_updates:
        raise RuntimeError(f"Unexpected resume step: {step}")
    print(json.dumps({"event": "ready", "resume_step": step,
                      "best_dev_wer": top[0]["wer"], "config": config}), flush=True)

    pending_batches = groups[step:step + 1] if smoke else groups[step:]
    started = time.monotonic()
    stopped_early = False
    with ThreadPoolExecutor(max_workers=12) as pool, ThreadPoolExecutor(max_workers=3) as prefetch:
        queued = deque()
        submitted = 0
        for _ in range(min(3, len(pending_batches))):
            queued.append(prefetch.submit(base.load_batch_audio, pending_batches[submitted], pool))
            submitted += 1
        end_step = step + 1 if smoke else total_updates
        for step in range(step + 1, end_step + 1):
            started_step = time.monotonic()
            data_started = time.monotonic()
            audio = queued.popleft().result()
            if submitted < len(pending_batches):
                queued.append(prefetch.submit(base.load_batch_audio,
                                               pending_batches[submitted], pool))
                submitted += 1
            batch = groups[step - 1]
            inputs, labels = base.collate(processor, batch, pool, audio=audio)
            data_seconds = time.monotonic() - data_started
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = continued_lr(step, total_updates)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                        error_if_nonfinite=True)
            optimizer.step()
            if smoke or step % 25 == 0 or step == total_updates:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - started
                record = {"step": step, "epoch": bisect_right(boundaries, step - 1) + 1,
                          "train_loss": float(loss.detach()),
                          "grad_norm": float(grad_norm), "lr": lr,
                          "records": len(batch), "data_seconds": data_seconds,
                          "step_seconds": time.monotonic() - started_step,
                          "elapsed_seconds": elapsed,
                          "eta_seconds": (total_updates - step) * elapsed /
                          max(1, step - int(state["step"])),
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
                with (location / "events.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if smoke:
                break
            if step % EVAL_EVERY == 0 or step == total_updates:
                heldout_loss = base.validation_loss(model, processor, heldout)
                dev_score = base.dev_score(model, processor, dev)
                old_best = min(item["wer"] for item in top)
                improved = dev_score["wer"] < old_best - MIN_WER_IMPROVEMENT
                bad_evals = 0 if improved else bad_evals + 1
                qualifies = len(top) < 5 or dev_score["wer"] < max(item["wer"] for item in top)
                if qualifies:
                    name = f"best_step_{step:06d}"
                    base.save_model(model, location / name)
                    top.append({"step": step, "wer": dev_score["wer"],
                                "cer": dev_score["cer"],
                                "heldout_loss": heldout_loss, "dir": name})
                    top.sort(key=lambda item: item["wer"])
                    for discarded in top[5:]:
                        shutil.rmtree(location / discarded["dir"])
                    top = top[:5]
                report = {"step": step, "epoch": bisect_right(boundaries, step - 1) + 1,
                          "heldout_loss": heldout_loss, "dev": dev_score,
                          "improved_by_at_least_0.1pp": improved,
                          "bad_evals": bad_evals, "best": top[0],
                          "top_checkpoints": top}
                (location / f"eval_{step:06d}.json").write_text(
                    json.dumps(report, indent=2) + "\n")
                pending = location / "latest_pending"
                if pending.exists():
                    shutil.rmtree(pending)
                pending.mkdir()
                torch.save({"step": step, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "top": top,
                            "bad_evals": bad_evals, "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state()}, pending / "trainer.pt")
                if latest.exists():
                    shutil.rmtree(latest)
                pending.rename(latest)
                commit()
                print(json.dumps({"event": "validation", **report}), flush=True)
                if bad_evals >= PATIENCE:
                    stopped_early = True
                    print(json.dumps({"event": "early_stop", "step": step,
                                      "best_dev_wer": top[0]["wer"]}), flush=True)
                    break

    if smoke:
        return {"smoke": True, "completed_step": step,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    result = {"status": "early_stopped" if stopped_early else "max_epochs",
              "completed_step": step, "best": top[0],
              "top_checkpoints": top, "bad_evals": bad_evals,
              "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    (location / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    commit()
    return result
