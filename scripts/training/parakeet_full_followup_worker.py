"""Short full-weight experiment with held-out loss and fixed 200-file Dev sample."""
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


import csv
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

BASE = Path("/merged/parakeet_ultra_step004600")
DATA = Path("/runs/main")
RUN = Path("/runs/experiments/parakeet_ultra_full_from_merged_v2")


def sha256(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest(name, processor):
    """Read prepared train or validation rows and tokenize targets within the followup limits."""
    rows = [json.loads(line) for line in (DATA / f"finetuning_data/{name}.jsonl").read_text().splitlines()]
    result = []
    for row in rows:
        tokens = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if 0 < len(tokens) <= 80 and 0 < float(row["duration"]) <= 12:
            result.append({**row, "tokens": tokens})
    return result


def dev_rows():
    """Load the fixed 200-record Dev sample and resolve prepared audio paths."""
    with (DATA / "quick_dev_results/dev_200.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise RuntimeError("Expected 200 unique Dev records")
    return rows


def dev_score(model, processor, rows):
    """Evaluate quick WER/CER for the followup model on fixed Dev records."""
    import torch
    import finetune_parakeet as ft
    import quick_dev_eval as quick
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text

    model.eval()
    normalizer = EnglishTextNormalizer()
    totals = [0.0, 0.0, 0.0, 0.0]
    predictions = []
    suppress = list(range(model.config.vocab_size,
                          model.config.vocab_size + len(model.config.durations)))
    with torch.inference_mode():
        for row in rows:
            path = Path("/prepared") / row["audio_filepath"]
            inputs = ft.input_features(processor, path)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.generate(**inputs, suppress_tokens=suppress)
            text = processor.decode(output.sequences[0], skip_special_tokens=True).strip()
            refs = [normalizer.norm(row["text"], apply_markup=True, remove_parentheses=value)
                    for value in (False, True)]
            normalized = normalize_text(text)
            we, wn = quick.score_pair(normalized, refs)
            ce, cn = quick.score_pair(normalized, refs, chars=True)
            totals = [x + y for x, y in zip(totals, (we, wn, ce, cn))]
            predictions.append({"id": row["id"], "raw_hypos": text})
    return {"records": len(rows), "wer": totals[0] / totals[1],
            "cer": totals[2] / totals[3], "predictions": predictions,
            "scoring": "200-record quick dual-reference normalization; not official sclite"}


def heldout_loss(model, processor, rows):
    """Measure validation loss on heldout Train records without updating the model."""
    import torch
    import finetune_parakeet as ft
    model.eval()
    with torch.no_grad():
        losses = [float(ft.loss_for(model, processor, row)) for row in rows]
    if any(not math.isfinite(value) for value in losses):
        raise RuntimeError("Nonfinite held-out loss")
    return sum(losses) / len(losses)


def save_model(model, path):
    """Save the full safetensors model and copy the processor files needed for standalone inference."""
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    for name in ("tokenizer.json", "generation_config.json"):
        shutil.copy2(BASE / name, path / name)


def train(commit, steps=300, smoke=False):
    """Fine-tune all merged Parakeet parameters with validation, Dev scoring, and volume checkpoint commits."""
    import torch
    from transformers import (ParakeetForTDT, ParakeetFeatureExtractor,
                              ParakeetProcessor, ParakeetTokenizer)
    import finetune_parakeet as ft
    import full_finetune_parakeet as full

    if steps < 1 or steps > 1000:
        raise ValueError("Bounded experiment supports 1-1000 updates")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected L40S GPU")
    torch.set_num_threads(8)
    torch.manual_seed(42)
    random.seed(42)
    source_report = json.loads((BASE / "merge_report.json").read_text())
    if sha256(BASE / "model.safetensors") != source_report["merged_file_sha256"]["model.safetensors"]:
        raise RuntimeError("Merged checkpoint hash mismatch")
    model = ParakeetForTDT.from_pretrained(str(BASE), local_files_only=True,
                                           dtype=torch.float32).to("cuda")
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = ParakeetProcessor(
        feature_extractor=ParakeetFeatureExtractor(feature_size=128),
        tokenizer=ParakeetTokenizer.from_pretrained(str(BASE), local_files_only=True))
    train_rows = manifest("train", processor)
    val_rows = manifest("validation", processor)
    if len(train_rows) < 1000 or len(val_rows) < 200:
        raise RuntimeError("Prepared train or held-out validation is too small")
    val_rows = val_rows[:200]
    dev = dev_rows() if not smoke else []
    location = RUN / "smoke" if smoke else RUN / "main"
    if location.exists() and any(location.iterdir()):
        raise RuntimeError(f"Experiment already exists: {location}")
    location.mkdir(parents=True)
    config = {"source_sha256": source_report["merged_file_sha256"],
              "train_manifest_sha256": sha256(DATA / "finetuning_data/train.jsonl"),
              "validation_manifest_sha256": sha256(DATA / "finetuning_data/validation.jsonl"),
              "dev_manifest_sha256": sha256(DATA / "quick_dev_results/dev_200.csv"),
              "steps": steps, "train_records": len(train_rows), "heldout_records": len(val_rows),
              "dev_records": len(dev), "full_parameters": sum(p.numel() for p in model.parameters()),
              "optimizer": "AdamW, FP32 parameters and states", "lr": 5e-6,
              "effective_batch": 4, "warmup_steps": min(10, max(1, steps // 10)),
              "min_lr_ratio": 0.1, "eval_every": 1 if smoke else 50,
              "precision": "FP32 weights + BF16 autocast", "gpu": torch.cuda.get_device_name()}
    (location / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"event": "setup", **config}), flush=True)
    baseline_val = heldout_loss(model, processor, val_rows[:5] if smoke else val_rows)
    baseline_dev = dev_score(model, processor, dev) if dev else None
    if baseline_dev:
        (location / "baseline_dev.json").write_text(json.dumps(baseline_dev, indent=2) + "\n")
    (location / "baseline.json").write_text(json.dumps({"heldout_loss": baseline_val,
                                                       "dev": {k: v for k, v in baseline_dev.items() if k != "predictions"}
                                                       if baseline_dev else None}, indent=2) + "\n")
    commit()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01, fused=True)
    ordered = ft.training_order(train_rows, 42, 4)
    cursor = 0
    best_val = baseline_val
    best_step = 0
    bad_evals = 0
    log = []
    started = time.monotonic()
    for step in range(1, steps + 1):
        full.training_mode(model)
        optimizer.zero_grad(set_to_none=True)
        batch = [ordered[(cursor + offset) % len(ordered)] for offset in range(4)]
        cursor += 4
        lr = ft.cosine_learning_rate(step, config["lr"], config["warmup_steps"],
                                     max(steps, config["warmup_steps"] + 1), 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = ft.batch_loss_for(model, processor, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                    error_if_nonfinite=True)
        optimizer.step()
        event = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad_norm),
                 "lr": lr, "elapsed_seconds": time.monotonic() - started,
                 "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        if step % config["eval_every"] == 0 or step == steps:
            current = heldout_loss(model, processor, val_rows[:5] if smoke else val_rows)
            event["heldout_loss"] = current
            if current < best_val:
                best_val, best_step, bad_evals = current, step, 0
                if not smoke:
                    save_model(model, location / "best_model")
                    commit()
            else:
                bad_evals += 1
            event["best_heldout_loss"] = best_val
            event["bad_evals"] = bad_evals
        log.append(event)
        with (location / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if step <= 3 or step % 10 == 0 or "heldout_loss" in event:
            print(json.dumps(event), flush=True)
        if not smoke and bad_evals >= 3:
            print(json.dumps({"event": "early_stop", "step": step}), flush=True)
            break
    if smoke:
        result = {"smoke": True, "completed_steps": len(log), "baseline_loss": baseline_val,
                  "final_loss": log[-1]["heldout_loss"], "peak_gpu_gb": log[-1]["peak_gpu_gb"]}
    else:
        save_model(model, location / "last_model")
        final_dev = dev_score(model, processor, dev)
        (location / "last_dev.json").write_text(json.dumps(final_dev, indent=2) + "\n")
        if best_step:
            best_model = ParakeetForTDT.from_pretrained(str(location / "best_model"),
                                                        local_files_only=True,
                                                        dtype=torch.bfloat16).to("cuda").eval()
            best_model.generation_config.decoder_start_token_id = best_model.config.blank_token_id
            best_dev = dev_score(best_model, processor, dev)
        else:
            best_dev = baseline_dev
        (location / "best_dev.json").write_text(json.dumps(best_dev, indent=2) + "\n")
        result = {"smoke": False, "completed_steps": len(log), "best_step": best_step,
                  "baseline_heldout_loss": baseline_val, "best_heldout_loss": best_val,
                  "baseline_dev": {k: v for k, v in baseline_dev.items() if k != "predictions"},
                  "best_dev": {k: v for k, v in best_dev.items() if k != "predictions"},
                  "last_dev": {k: v for k, v in final_dev.items() if k != "predictions"},
                  "peak_gpu_gb": max(item["peak_gpu_gb"] for item in log)}
    (location / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    commit()
    return result
