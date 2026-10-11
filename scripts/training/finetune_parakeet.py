#!/usr/bin/env python3
"""Local Ultra TDT LoRA training; see docs/guides/FINETUNING.md for recipe and limitations."""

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

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import quick_dev_eval as quick

ROOT = Path(os.environ.get("SAPC_TRAIN_ROOT", _PROJECT_ROOT))
DATA = ROOT / "finetuning_data"


def clean_text(raw):
    """Retain spoken words, casing/punctuation; omit annotation-only content."""
    text = re.sub(r"^#dis\s*", "", raw.strip())
    if re.search(r"\{\s*[wu]\s*:|\bunk\b", text, re.I):
        return None  # Unknown speech is not a known training target.
    text = re.sub(r"\[[^\]]*\]", " ", text)
    for left, right in [(r"\(", r"\)"), (r"\{", r"\}")]:
        text = re.sub(left + r"([^(){}]*)" + right,
                      lambda m: re.sub(r"^\s*[A-Za-z]+:\s*", "", m[1]), text)
    text = re.sub(r"\b\w+-(?=\s|$)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or any(c in text for c in "{}[]()#"):
        return None
    return text


def prepare(args):
    """Build LoRA train and speaker-heldout validation manifests from local metadata, excluding ambiguous labels."""
    DATA.mkdir(exist_ok=True)
    dev_speakers = {p.stem for p in (ROOT / "dev").glob("*.json")}
    train_paths = sorted((ROOT / "train").glob("*.json"))
    overlap = dev_speakers & {p.stem for p in train_paths}
    if overlap:
        raise RuntimeError(f"Train/dev speaker overlap: {len(overlap)}")
    heldout = set(sorted((p.stem for p in train_paths), key=quick.hash_key)[:20])
    candidates, seen, counts = [], set(), Counter()
    for path in train_paths:
        data = json.loads(path.read_text())
        for item in data.get("Files", []):
            name = Path(str(item.get("Filename", ""))).name
            raw = (item.get("Prompt") or {}).get("Transcript")
            counts["metadata_entries"] += 1
            if not name.endswith(".wav") or not raw or name in seen:
                counts["missing_text_or_duplicate"] += 1
                continue
            seen.add(name)
            text = clean_text(str(raw))
            if text is None:
                counts["ambiguous_transcript"] += 1
                continue
            candidates.append({"id": Path(name).stem, "speaker": path.stem,
                               "audio_filepath": str(ROOT / "train" / path.stem / name),
                               "text": text})
    def inspect(row):
        """Check the candidate WAV format and attach its duration, returning None for unusable audio."""
        try:
            with wave.open(row["audio_filepath"], "rb") as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                    return None
                return {**row, "duration": f.getnframes() / 16000}
        except (OSError, wave.Error):
            return None
    valid, train = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, row in enumerate(pool.map(inspect, candidates), 1):
            if row is None:
                counts["missing_or_invalid_audio"] += 1
            elif not 0.5 <= row["duration"] <= args.max_duration:
                counts["duration_excluded"] += 1
            else:
                (valid if row["speaker"] in heldout else train).append(row)
            if index % 25000 == 0:
                print(f"Scanned {index}/{len(candidates)} recordings", flush=True)
    # Five stable samples per held-out speaker, never used for optimization.
    validation = []
    for speaker in sorted(heldout):
        validation += sorted((r for r in valid if r["speaker"] == speaker),
                             key=lambda r: quick.hash_key(r["id"]))[:5]
    for name, rows in [("train", train), ("validation", validation)]:
        with (DATA / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {**counts, "train_recordings": len(train), "train_hours": sum(r['duration'] for r in train)/3600,
               "validation_recordings": len(validation), "heldout_train_speakers": sorted(heldout),
               "max_duration": args.max_duration, "train_dev_speaker_overlap": len(overlap)}
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def load_model(adapter=None):
    """Load Parakeet on CUDA with a saved adapter or a new rank-8 q_proj/v_proj LoRA configuration."""
    import torch
    from transformers import ParakeetForTDT, ParakeetFeatureExtractor, ParakeetTokenizer, ParakeetProcessor
    from peft import LoraConfig, get_peft_model, PeftModel
    base = Path(os.environ.get("PARAKEET_MODEL_DIR", ROOT / "parakeet-ultra"))
    model = ParakeetForTDT.from_pretrained(str(base), local_files_only=True,
                                         dtype=torch.bfloat16).to("cuda")
    processor = ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                                  tokenizer=ParakeetTokenizer.from_pretrained(str(base), local_files_only=True))
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                                target_modules=["q_proj", "v_proj"], bias="none"))
    return model, processor


def input_features(processor, path):
    """Read one WAV and compute CUDA BF16 Parakeet features for training or evaluation."""
    import torch
    audio = quick.read_audio(path)
    return processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda").to(dtype=torch.bfloat16)


def loss_for(model, processor, row):
    """Compute the native TDT loss for one tokenized training record under BF16 autocast."""
    import torch
    inputs = input_features(processor, row["audio_filepath"])
    labels = torch.tensor([row["tokens"]], dtype=torch.long, device="cuda")
    start = torch.full((1, 1), model.config.blank_token_id, device="cuda", dtype=torch.long)
    decoder_ids = torch.cat([start, labels], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(**inputs, decoder_input_ids=decoder_ids, labels=labels, use_decoder_cache=False)
    return output.loss


def batch_loss_for(model, processor, rows):
    """Native TDT mean loss for one padded audio/label microbatch."""
    import torch

    if len(rows) == 1:
        return loss_for(model, processor, rows[0])
    if not rows:
        raise ValueError("Empty microbatch")
    # Modal Volume small-file latency dominates cold batches. Decode the
    # independent WAVs concurrently while preserving label/audio order.
    with ThreadPoolExecutor(max_workers=min(16, len(rows))) as pool:
        audio = list(pool.map(quick.read_audio,
                              (row["audio_filepath"] for row in rows)))
    inputs = processor(
        audio,
        sampling_rate=16000, return_tensors="pt", return_attention_mask=True,
    ).to("cuda").to(dtype=torch.bfloat16)
    labels = torch.full(
        (len(rows), max(len(row["tokens"]) for row in rows)),
        model.config.pad_token_id, dtype=torch.long, device="cuda",
    )
    for index, row in enumerate(rows):
        labels[index, :len(row["tokens"])] = torch.tensor(
            row["tokens"], dtype=torch.long, device="cuda"
        )
    start = torch.full(
        (len(rows), 1), model.config.blank_token_id,
        dtype=torch.long, device="cuda",
    )
    decoder_ids = torch.cat([start, labels], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            **inputs, decoder_input_ids=decoder_ids,
            labels=labels, use_decoder_cache=False,
        )
    return output.loss


def read_manifest(name, processor, max_tokens):
    """Read and tokenize a training split, retaining only labels within the configured token limit."""
    rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines()]
    result = []
    for row in rows:
        tokens = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if 0 < len(tokens) <= max_tokens:
            result.append({**row, "tokens": tokens})
    return result


def manifest_hashes():
    """Hash the train and heldout validation JSONL files to prevent mismatched training resumes."""
    paths = {"train_manifest_sha256": DATA / "train.jsonl",
             "validation_manifest_sha256": DATA / "validation.jsonl"}
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}


def training_order(rows, seed, microbatch):
    """Shuffle, then group similarly sized clips to reduce padding per GPU batch."""
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if microbatch > 1:
        window_size = 512
        for begin in range(0, len(rows), window_size):
            ordered = sorted(rows[begin:begin + window_size], key=lambda row: row["duration"])
            groups = [ordered[index:index + microbatch]
                      for index in range(0, len(ordered), microbatch)]
            rng.shuffle(groups)
            rows[begin:begin + window_size] = [row for group in groups for row in group]
    return rows


def cosine_learning_rate(step, base_lr, warmup_steps, schedule_steps, min_lr_ratio):
    """Linear warmup followed by cosine decay to a fixed learning-rate floor."""
    if not (0 < warmup_steps < schedule_steps and 0 <= min_lr_ratio < 1):
        raise ValueError("Invalid cosine schedule")
    if step <= warmup_steps:
        return base_lr * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / (schedule_steps - warmup_steps))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) *
                      (1 + math.cos(math.pi * progress)) / 2)


def reconcile_resume_log(run, checkpoint_step):
    """Keep only committed updates; preserve any interrupted tail for diagnosis."""
    path = run / "train_log.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    kept, tail = [], []
    last_step = 0
    for line in lines:
        if last_step == checkpoint_step:
            tail.append(line)
            continue
        record = json.loads(line)
        if record["step"] != last_step + 1:
            raise ValueError("Training log is not contiguous before the saved checkpoint")
        kept.append(line)
        last_step = record["step"]
    if last_step != checkpoint_step:
        raise ValueError("Training log does not reach the saved checkpoint")
    if tail:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        (run / f"interrupted_tail_{stamp}.jsonl").write_text("".join(tail))
        temporary = run / "train_log.next.jsonl"
        temporary.write_text("".join(kept))
        temporary.replace(path)
    return len(tail)


def evaluate(model, processor, run, label):
    """Decode the fixed Dev sample and save quick normalized predictions and WER/CER for a named evaluation."""
    import torch
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    model.eval()
    normalizer = EnglishTextNormalizer()
    totals = [0., 0., 0., 0.]
    details = []
    with torch.inference_mode():
        for row in quick.load_rows():
            inputs = input_features(processor, ROOT / row["audio_filepath"])
            output = model.generate(**inputs, suppress_tokens=list(range(model.config.vocab_size,
                                   model.config.vocab_size + len(model.config.durations))))
            hyp = processor.decode(output.sequences[0], skip_special_tokens=True).strip()
            refs = [normalizer.norm(row["text"], apply_markup=True, remove_parentheses=x) for x in [False, True]]
            norm = normalize_text(hyp)
            we, wn = quick.score_pair(norm, refs)
            ce, cn = quick.score_pair(norm, refs, chars=True)
            totals = [a+b for a,b in zip(totals, [we,wn,ce,cn])]
            details.append({**row,"raw_hypos":hyp,"word_errors":we,"words":wn,"char_errors":ce,"chars":cn})
    with (run / f"{label}_dev_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    metrics = {"n_utts":len(details), "wer":totals[0]/totals[1], "cer":totals[2]/totals[3],
               "scoring":"Same quick-dev dual-reference clipped score; not official sclite scoring"}
    (run / f"{label}_dev_metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(label, metrics, flush=True)
    return metrics


def train(args, checkpoint_callback=None):
    """Train or resume LoRA with saved optimizer/RNG state, scheduled validation, and checkpoint commit callbacks."""
    import torch
    run = ROOT / args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(4)
    model, processor = load_model()
    train_rows = read_manifest("train", processor, args.max_tokens)
    val_rows = read_manifest("validation", processor, args.max_tokens)
    min_validation = 1 if getattr(args, "smoke", False) else 200
    if not train_rows or len(val_rows) < min_validation:
        raise RuntimeError(f"Too few eligible train/validation rows: {len(train_rows)}/{len(val_rows)}")
    microbatch = getattr(args, "microbatch", 1)
    dev_every = getattr(args, "dev_every", 0)
    if (args.steps < 0 or args.accumulation < 1 or microbatch < 1
            or args.eval_every < 1 or dev_every < 0 or args.warmup_steps < 1
            or getattr(args, "max_run_seconds", 0) < 0):
        raise ValueError("Invalid steps, microbatch, accumulation, evaluation cadence, or time limit")
    if args.steps == 0:
        args.steps = math.ceil(len(train_rows) / (microbatch * args.accumulation))
    schedule_steps = getattr(args, "schedule_steps", 0) or args.steps
    min_lr_ratio = getattr(args, "min_lr_ratio", 0.1)
    patience = getattr(args, "early_stop_patience", 0)
    min_delta = getattr(args, "early_stop_min_delta", 0.0)
    if (schedule_steps <= args.warmup_steps or not 0 <= min_lr_ratio < 1
            or patience < 0 or min_delta < 0):
        raise ValueError("Invalid cosine schedule or early-stopping parameters")
    train_rows = training_order(train_rows, args.seed, microbatch)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9,0.98), weight_decay=1e-3)
    start_step, cursor, best = 0, 0, float("inf")
    patience_best, bad_evals, train_loss_ema = float("inf"), 0, None
    checkpoint = run / "resume.pt"
    fingerprints = manifest_hashes()
    if (run / "config.json").exists() and not args.resume:
        raise RuntimeError(f"Run already exists: {run}; use --resume or a different --run-dir")
    if args.resume:
        previous = json.loads((run / "config.json").read_text())
        for key in ("seed", "max_duration", "max_tokens", "accumulation", "microbatch",
                    "lr", "warmup_steps", "schedule_steps", "min_lr_ratio",
                    "early_stop_patience", "early_stop_min_delta", "smoke"):
            old_value = previous.get(key, False if key == "smoke" else 1) if key in ("smoke", "microbatch") else previous[key]
            new_value = (schedule_steps if key == "schedule_steps" else
                         getattr(args, key, 1) if key == "microbatch" else getattr(args, key))
            if new_value != old_value:
                raise ValueError(f"Resume requires the original {key}={old_value}")
        if len(train_rows) != previous["eligible_train_recordings"]:
            raise ValueError("Prepared train manifest changed since this run started")
        for key, value in fingerprints.items():
            if key in previous and previous[key] != value:
                raise ValueError(f"Prepared manifest changed since this run started: {key}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, cursor, best = state["step"], state["cursor"], state["best"]
        if start_step > args.steps or cursor != start_step * microbatch * args.accumulation:
            raise ValueError("Checkpoint step/cursor is incompatible with the requested training")
        patience_best = state.get("patience_best", best)
        bad_evals = state.get("bad_evals", 0)
        train_loss_ema = state.get("train_loss_ema")
        torch.set_rng_state(state["rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])
        archived = reconcile_resume_log(run, start_step)
        print(json.dumps({"event":"resume", "checkpoint_step":start_step,
                          "next_step":start_step + 1, "cursor":cursor,
                          "archived_uncommitted_log_lines":archived,
                          "best_validation_loss":best, "validation_bad_evals":bad_evals}), flush=True)
    config = {**vars(args), "schedule_steps":schedule_steps,
              "effective_batch_size":microbatch * args.accumulation,
              "eligible_train_recordings":len(train_rows), "validation_records":len(val_rows),
              "trainable_parameters":sum(p.numel() for p in params),"method":"encoder q/v LoRA, r=8, alpha=16",
              "base_weights":"parakeet-ultra/model.safetensors", "dtype":"bfloat16", **fingerprints}
    if not args.resume:
        (run / "config.json").write_text(json.dumps(config,indent=2)+"\n")
    print(json.dumps(config,indent=2), flush=True)
    if not args.resume and not getattr(args, "smoke", False):
        evaluate(model, processor, run, "baseline")
    def validation_loss():
        """Measure heldout loss in evaluation mode without computing parameter gradients."""
        model.eval()
        with torch.no_grad():
            values = [float(loss_for(model,processor,row)) for row in val_rows]
        return sum(values)/len(values)
    if not args.resume:
        best = validation_loss()
        patience_best = best
        model.save_pretrained(run/"best_adapter")
        print(f"Initial heldout-train loss: {best:.5f}", flush=True)
    # The backbone is frozen. Its training-mode dropout causes occasional
    # thousand-fold TDT loss spikes on identical clips; LoRA gradients still
    # flow with all modules in eval mode.
    model.eval()
    started = time.monotonic()
    from peft import get_peft_model_state_dict
    with (run/"train_log.jsonl").open("a") as log:
        for step in range(start_step+1, args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            losses, ids = [], []
            current_lr = cosine_learning_rate(
                step, args.lr, args.warmup_steps, schedule_steps, min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            for _ in range(args.accumulation):
                rows = [train_rows[(cursor + offset) % len(train_rows)]
                        for offset in range(microbatch)]
                cursor += microbatch
                ids.extend(row["id"] for row in rows)
                loss = batch_loss_for(model, processor, rows)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at step {step}, recordings {ids}")
                (loss/args.accumulation).backward()
                losses.append(float(loss.detach()))
            grad_norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            optimizer.step()
            current_loss = sum(losses) / len(losses)
            train_loss_ema = (current_loss if train_loss_ema is None else
                              0.95 * train_loss_ema + 0.05 * current_loss)
            record = {"step":step,"loss":current_loss,"train_loss_ema":train_loss_ema,
                      "learning_rate":current_lr,"microbatch_losses":losses,
                      "sample_ids":ids,"grad_norm":float(grad_norm),
                      "seconds":round(time.monotonic()-started,2),"peak_gpu_gb":torch.cuda.max_memory_allocated()/1e9}
            time_limit = getattr(args, "max_run_seconds", 0)
            time_up = bool(time_limit and time.monotonic() - started >= time_limit)
            saved_checkpoint = False
            early_stop = False
            periodic_dev = bool(not getattr(args, "smoke", False) and dev_every
                                and step % dev_every == 0 and step < args.steps)
            if step % args.eval_every == 0 or step == args.steps or time_up or periodic_dev:
                value = validation_loss(); record["validation_loss"] = value
                meaningful_improvement = value < patience_best - min_delta
                if meaningful_improvement:
                    patience_best, bad_evals = value, 0
                else:
                    bad_evals += 1
                record["best_validation_loss"] = min(best, value)
                record["validation_bad_evals"] = bad_evals
                if value < best:
                    best = value; model.save_pretrained(run/"best_adapter")
                model.save_pretrained(run/"last_adapter")
                if periodic_dev:
                    metrics = evaluate(model, processor, run, f"step{step:06d}")
                    record["dev_sample_wer"] = metrics["wer"]
                    record["dev_sample_cer"] = metrics["cer"]
                early_stop = bool(patience and bad_evals >= patience)
                if early_stop:
                    record["early_stop"] = True
                next_checkpoint = run / "resume.next.pt"
                torch.save({"adapter":get_peft_model_state_dict(model),"optimizer":optimizer.state_dict(),
                            "step":step,"cursor":cursor,"best":best,
                            "patience_best":patience_best,"bad_evals":bad_evals,
                            "train_loss_ema":train_loss_ema,"rng":torch.get_rng_state(),
                            "cuda_rng":torch.cuda.get_rng_state_all()},next_checkpoint)
                next_checkpoint.replace(checkpoint)
                saved_checkpoint = True
            elapsed = time.monotonic() - started
            remaining = round(elapsed / (step - start_step) * (args.steps - step))
            record["eta_seconds"] = remaining
            record["estimated_finish_utc"] = (
                datetime.now(timezone.utc) + timedelta(seconds=remaining)
            ).isoformat()
            log.write(json.dumps(record)+"\n");log.flush()
            if saved_checkpoint and checkpoint_callback is not None:
                checkpoint_callback()
            print(json.dumps(record),flush=True)
            if time_up:
                print(f"Stopped after {step} steps at the run time limit; resume from {checkpoint}", flush=True)
                return
            if early_stop:
                print(f"Early stopping at step {step}: held-out Train loss did not improve", flush=True)
                break
    if getattr(args, "smoke", False):
        return
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    model, processor = load_model(run/"best_adapter")
    evaluate(model,processor,run,"finetuned")
    compare(args)


def diagnose(args):
    """Inspect adapter training loss and decoder behavior on diagnostic records without updating weights."""
    import torch
    run = ROOT / args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    model, processor = load_model()
    rows = read_manifest("train", processor, args.max_tokens)
    random.Random(args.seed).shuffle(rows)
    if args.training_forward:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.train()
    else:
        model.eval()
    diagnostics = []
    for row in rows[:args.limit]:
            if args.training_forward:
                loss = loss_for(model, processor, row)
                value = float(loss.detach())
                loss.backward()
                model.zero_grad(set_to_none=True)
            else:
                with torch.inference_mode():
                    value = float(loss_for(model, processor, row))
            inputs = input_features(processor, row["audio_filepath"])
            model.eval()
            with torch.inference_mode():
                output = model.generate(**inputs, suppress_tokens=list(range(model.config.vocab_size,
                                        model.config.vocab_size + len(model.config.durations))))
            pred = processor.decode(output.sequences[0], skip_special_tokens=True).strip()
            diagnostics.append({"id": row["id"], "duration": row["duration"],
                                "tokens": len(row["tokens"]), "loss": value,
                                "text": row["text"], "prediction": pred})
            print(json.dumps(diagnostics[-1], ensure_ascii=False), flush=True)
            if args.training_forward:
                model.train()
    with (run / "loss_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diagnostics[0]))
        writer.writeheader(); writer.writerows(diagnostics)


def compare(args):
    """Compare saved baseline and finetuned Dev metrics and summarize the associated training history."""
    run = ROOT / args.run_dir
    baseline = json.loads((run / "baseline_dev_metrics.json").read_text())
    finetuned = json.loads((run / "finetuned_dev_metrics.json").read_text())
    def read_rows(label):
        """Read saved prediction/detail CSV rows for baseline and finetuned comparison."""
        with (run / f"{label}_dev_predictions.csv").open(newline="") as f:
            return list(csv.DictReader(f))
    before, after = read_rows("baseline"), read_rows("finetuned")
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise RuntimeError("Before and after dev IDs differ")
    differences = [float(b["word_errors"]) - float(a["word_errors"])
                   for a, b in zip(before, after)]
    rng = random.Random(20260926)
    bootstrap = []
    for _ in range(5000):
        indices = rng.choices(range(len(before)), k=len(before))
        old_errors = sum(float(before[i]["word_errors"]) for i in indices)
        old_words = sum(float(before[i]["words"]) for i in indices)
        new_errors = sum(float(after[i]["word_errors"]) for i in indices)
        new_words = sum(float(after[i]["words"]) for i in indices)
        bootstrap.append(100 * (new_errors / new_words - old_errors / old_words))
    bootstrap.sort()
    result = {"baseline": baseline, "finetuned": finetuned,
              "wer_delta_points": 100 * (finetuned["wer"] - baseline["wer"]),
              "cer_delta_points": 100 * (finetuned["cer"] - baseline["cer"]),
              "dev_recordings_better": sum(x < 0 for x in differences),
              "dev_recordings_worse": sum(x > 0 for x in differences),
              "dev_recordings_same": sum(x == 0 for x in differences),
              "paired_bootstrap_95_wer_delta_points": [bootstrap[125], bootstrap[4874]],
              "bootstrap_note": f"Paired utterance bootstrap, 5000 resamples of this fixed {len(before)}-file sample; not a full-Dev confidence interval"}
    log_rows = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
    result["best_validation_loss"] = min(row["validation_loss"] for row in log_rows
                                         if "validation_loss" in row)
    (run / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    """Dispatch manifest preparation, LoRA training, evaluation, diagnostics, or saved-result comparison."""
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","train","evaluate","diagnose","compare"])
    p.add_argument("--run-dir",default="finetuning_runs/ultra_lora_pilot")
    p.add_argument("--max-duration",type=float,default=12)
    p.add_argument("--max-tokens",type=int,default=80)
    p.add_argument("--steps",type=int,default=0,
                   help="optimizer updates; 0 (default) processes one full train-manifest pass")
    p.add_argument("--accumulation",type=int,default=4)
    p.add_argument("--microbatch",type=int,default=1,
                   help="recordings processed together in one GPU forward pass")
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--warmup-steps",type=int,default=20)
    p.add_argument("--schedule-steps",type=int,default=0)
    p.add_argument("--min-lr-ratio",type=float,default=0.1)
    p.add_argument("--early-stop-patience",type=int,default=0)
    p.add_argument("--early-stop-min-delta",type=float,default=0.0)
    p.add_argument("--eval-every",type=int,default=50)
    p.add_argument("--dev-every",type=int,default=0,
                   help="score the fixed Dev sample every N updates; 0 disables it")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int,default=40)
    p.add_argument("--training-forward",action="store_true")
    p.add_argument("--smoke",action="store_true",help="Tiny optimizer/checkpoint test; skip Dev scoring")
    p.add_argument("--max-run-seconds",type=int,default=0,
                   help="Save a checkpoint and stop after this many seconds; 0 disables the limit")
    args=p.parse_args()
    if args.action=="prepare": prepare(args)
    elif args.action=="train": train(args)
    elif args.action=="diagnose": diagnose(args)
    elif args.action=="compare": compare(args)
    else:
        run=ROOT/args.run_dir
        model,processor=load_model(run/"best_adapter")
        evaluate(model,processor,run,"finetuned")


if __name__=="__main__": main()
