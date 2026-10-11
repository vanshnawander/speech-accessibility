#!/usr/bin/env python3
"""Full-weight Parakeet Ultra TDT training on SAPC2. See docs/guides/FULL_FINETUNING.md."""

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
import json
import math
import random
import re
import shutil
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import finetune_parakeet as pilot
import quick_dev_eval as quick

ROOT = _PROJECT_ROOT
DATA = ROOT / "full_finetuning_data"


def emit(run, event, **fields):
    """Append a finite UTC-stamped event to the run JSONL log and print the same record."""
    record = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (run / "events.jsonl").open("a") as out:
        out.write(line + "\n")
    return record


def audio_info(row):
    """Validate a local PCM16 WAV and attach its duration; return None when it cannot be used."""
    try:
        with wave.open(row["audio_filepath"], "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                return None
            duration = audio.getnframes() / 16000
        return {**row, "duration": round(duration, 5)} if duration > 0 else None
    except (OSError, wave.Error):
        return None


def prepare(args):
    """Write full-finetuning train and Dev manifests after speaker-overlap, label, and audio checks."""
    DATA.mkdir(exist_ok=True)
    train_meta = sorted((ROOT / "train").glob("*.json"))
    dev_meta = sorted((ROOT / "dev").glob("*.json"))
    overlap = {p.stem for p in train_meta} & {p.stem for p in dev_meta}
    if overlap:
        raise RuntimeError(f"Train/dev speaker overlap: {sorted(overlap)}")
    summary = {"speaker_overlap": 0, "train_speakers": len(train_meta), "dev_speakers": len(dev_meta)}
    for split, paths in (("train", train_meta), ("dev", dev_meta)):
        counts = Counter()
        candidates = []
        seen = set()
        for meta in paths:
            for item in json.loads(meta.read_text()).get("Files", []):
                counts["metadata_entries"] += 1
                name = Path(str(item.get("Filename", ""))).name
                raw = (item.get("Prompt") or {}).get("Transcript")
                if not name.lower().endswith(".wav") or not raw:
                    counts["missing_text_or_non_wav"] += 1
                    continue
                key = (meta.stem, name)
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                text = pilot.clean_text(str(raw)) if split == "train" else str(raw).strip().replace("\n", " ")
                if not text:
                    counts["ambiguous_or_empty_transcript"] += 1
                    continue
                candidates.append({"id": Path(name).stem, "speaker": meta.stem,
                                   "audio_filepath": str(ROOT / split / meta.stem / name), "text": text})
        output = DATA / f"{split}.jsonl"
        temp = DATA / f"{split}.next.jsonl"
        durations = Counter()
        with temp.open("w") as out, ThreadPoolExecutor(max_workers=12) as pool:
            for idx, row in enumerate(pool.map(audio_info, candidates), 1):
                if row is None:
                    counts["missing_or_invalid_audio"] += 1
                else:
                    d = row["duration"]
                    durations["under_0.5s" if d < .5 else "0.5-12s" if d <= 12 else
                              "12-30s" if d <= 30 else "30-60s" if d <= 60 else "over_60s"] += 1
                    counts["recordings"] += 1
                    counts["audio_seconds"] += d
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if idx % 25000 == 0:
                    print(f"{split}: scanned {idx}/{len(candidates)}", flush=True)
        temp.replace(output)
        summary[split] = {**counts, "duration_bins": dict(durations), "manifest": str(output)}
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def load_model():
    """Load the complete local Parakeet base model on CUDA for full parameter training."""
    import torch
    from transformers import ParakeetForTDT, ParakeetFeatureExtractor, ParakeetTokenizer, ParakeetProcessor
    base = ROOT / "parakeet-ultra"
    model = ParakeetForTDT.from_pretrained(str(base), local_files_only=True, dtype=torch.bfloat16).to("cuda")
    processor = ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                                  tokenizer=ParakeetTokenizer.from_pretrained(str(base), local_files_only=True))
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad_(True)
    return model, processor


def training_mode(model):
    """Enable training while applying the intended batch-normalization and regularization settings."""
    import torch
    model.train()
    # The LoRA pilot found unstable TDT loss when stochastic encoder dropout was
    # active. Keep checkpointed encoder blocks in training mode but zero dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        for attr in ("dropout", "dropout_positions", "activation_dropout", "attention_dropout", "layerdrop"):
            if hasattr(module, attr) and isinstance(getattr(module, attr), (float, int)):
                setattr(module, attr, 0.0)


def rows_from_manifest(split):
    """Read a prepared split manifest; fail with a preparation instruction when it is missing."""
    path = DATA / f"{split}.jsonl"
    if not path.exists():
        raise RuntimeError(f"Missing {path}; first run 'prepare'")
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def training_features(processor, row):
    """Remove low-energy pauses on >30s clips to keep the exact utterance target."""
    import numpy as np
    import torch
    if row["duration"] <= 30:
        return pilot.input_features(processor, row["audio_filepath"]), row["duration"]
    samples = quick.read_audio(row["audio_filepath"])
    frame = 1600  # 100 ms
    count = len(samples) // frame
    if count:
        rms = np.sqrt(np.mean(samples[:count * frame].reshape(count, frame) ** 2, axis=1))
        threshold = max(0.0008, min(0.003, float(rms.max()) * 0.02))
        active = rms > threshold
        # Preserve 100 ms either side of each active frame, including low-energy transitions.
        keep = np.convolve(active.astype(np.int8), np.ones(3, dtype=np.int8), mode="same") > 0
        if keep.any():
            compact = samples[:count * frame].reshape(count, frame)[keep].reshape(-1)
            if len(samples) > count * frame:
                compact = np.concatenate((compact, samples[count * frame:]))
            samples = compact
    features = processor(samples, sampling_rate=16000, return_tensors="pt").to("cuda").to(dtype=torch.bfloat16)
    return features, len(samples) / 16000


def train_step(model, processor, row):
    """Compute and backpropagate full-model TDT loss for one recording.

    Return the detached loss and effective audio duration after pause compaction.
    The caller performs the optimizer update. Empty targets and nonfinite loss
    raise before a checkpoint can record the update as successful.
    """
    import torch
    tokens = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
    if not tokens:
        raise RuntimeError(f"Empty token sequence for {row['id']}")
    inputs, effective_seconds = training_features(processor, row)
    labels = torch.tensor([tokens], dtype=torch.long, device="cuda")
    start = torch.full((1, 1), model.config.blank_token_id, device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        encoder = model.get_audio_features(**inputs)
        decoder = model.decoder(torch.cat([start, labels], dim=1), cache=None)
        loss = chunked_tdt_loss(model, encoder, decoder, labels)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Nonfinite TDT loss on {row['id']}: {loss}")
    loss.backward()
    return float(loss.detach()), effective_seconds


def chunked_tdt_loss(model, encoder, decoder, labels, chunk_frames=8):
    """Exact TDT DP with rematerialized joint logits, avoiding the T*U*V tensor."""
    import torch
    from torch.utils.checkpoint import checkpoint
    blank_id = model.config.blank_token_id
    vocab = model.config.vocab_size
    duration_values = model.config.durations
    max_t = int(encoder.attention_mask.sum(-1).max())
    encoder_states = encoder.pooler_output[:, :max_t]
    max_u = decoder.shape[1]

    def probabilities(enc_chunk, dec_states):
        """Materialize reduced blank, label, and duration log probabilities for a rematerialized joint-logit chunk."""
        logits = model.joint(encoder_hidden_states=enc_chunk[:, :, None, :],
                             decoder_hidden_states=dec_states[:, None, :, :]).squeeze(2)
        token_log = torch.log_softmax(logits[..., :vocab].float(), dim=-1)
        duration_log = torch.log_softmax(logits[..., vocab:].float(), dim=-1)
        blank_log = token_log[..., blank_id]
        label_log = torch.gather(token_log[:, :, :max_u-1], -1,
                                 labels[:, None, :, None].expand(-1, enc_chunk.shape[1], -1, -1)).squeeze(-1)
        return blank_log, label_log, duration_log

    pieces = [checkpoint(probabilities, encoder_states[:, t:t+chunk_frames], decoder,
                         use_reentrant=False) for t in range(0, max_t, chunk_frames)]
    blanks = torch.cat([x[0] for x in pieces], dim=1)
    labels_log = torch.cat([x[1] for x in pieces], dim=1)
    durations = torch.cat([x[2] for x in pieces], dim=1)
    if labels.shape[0] != 1:
        raise ValueError("The compact TDT kernel is specialized for microbatch size one")
    return compact_tdt_dp(blanks[0], labels_log[0], durations[0], duration_values)


def compact_tdt_dp(blanks, label_log, durations, duration_values):
    """Exact TDT forward/backward on reduced log-probs, without an autograd DP graph."""
    import torch

    class TDTDP(torch.autograd.Function):
        """Compute exact TDT dynamic programming with a custom backward over reduced log probabilities."""
        @staticmethod
        def forward(ctx, blank, label, duration):
            """Compute TDT forward scores and retain the reduced inputs needed by the custom backward."""
            time_steps, states = blank.shape
            device = blank.device
            negative = torch.tensor(float("-inf"), device=device)
            alpha = torch.full((time_steps, states), float("-inf"), device=device)
            alpha[0, 0] = 0.0
            for diagonal in range(1, time_steps + states - 1):
                u = torch.arange(max(0, diagonal - time_steps + 1), min(diagonal + 1, states), device=device)
                t = diagonal - u
                arcs = []
                for i, d in enumerate(duration_values):
                    prior = t - d
                    valid_t = prior >= 0
                    if not valid_t.any():
                        continue
                    prior = prior.clamp(min=0)
                    if d > 0:
                        arc = alpha[prior, u] + blank[prior, u] + duration[prior, u, i]
                        arcs.append(torch.where(valid_t, arc, negative))
                    valid_u = u > 0
                    if (valid_t & valid_u).any():
                        before_u = (u - 1).clamp(min=0)
                        arc = alpha[prior, before_u] + label[prior, before_u.clamp(max=states-2)] + duration[prior, before_u, i]
                        arcs.append(torch.where(valid_t & valid_u, arc, negative))
                if arcs:
                    alpha[t, u] = torch.logsumexp(torch.stack(arcs), dim=0)

            final_arcs = []
            for i, d in enumerate(duration_values):
                if d > 0 and time_steps - d >= 0:
                    t = time_steps - d
                    final_arcs.append(alpha[t, -1] + blank[t, -1] + duration[t, -1, i])
            log_probability = torch.logsumexp(torch.stack(final_arcs), dim=0)

            beta = torch.full_like(alpha, float("-inf"))
            for diagonal in range(time_steps + states - 2, -1, -1):
                u = torch.arange(max(0, diagonal - time_steps + 1), min(diagonal + 1, states), device=device)
                t = diagonal - u
                arcs = []
                for i, d in enumerate(duration_values):
                    target_t = t + d
                    valid_t = target_t < time_steps
                    clipped_t = target_t.clamp(max=time_steps-1)
                    if d > 0:
                        arc = blank[t, u] + duration[t, u, i] + beta[clipped_t, u]
                        arcs.append(torch.where(valid_t, arc, negative))
                        terminal = (target_t == time_steps) & (u == states - 1)
                        arcs.append(torch.where(terminal, blank[t, u] + duration[t, u, i], negative))
                    valid_u = u < states - 1
                    if (valid_t & valid_u).any():
                        target_u = (u + 1).clamp(max=states-1)
                        arc = label[t, u.clamp(max=states-2)] + duration[t, u, i] + beta[clipped_t, target_u]
                        arcs.append(torch.where(valid_t & valid_u, arc, negative))
                if arcs:
                    beta[t, u] = torch.logsumexp(torch.stack(arcs), dim=0)

            grad_blank = torch.zeros_like(blank)
            grad_label = torch.zeros_like(label)
            grad_duration = torch.zeros_like(duration)
            for i, d in enumerate(duration_values):
                count = time_steps - d
                if count > 0:
                    if d > 0:
                        posterior = torch.exp(alpha[:count] + blank[:count] + duration[:count, :, i]
                                              + beta[d:] - log_probability)
                        grad_blank[:count] -= posterior
                        grad_duration[:count, :, i] -= posterior
                    posterior = torch.exp(alpha[:count, :-1] + label[:count] + duration[:count, :-1, i]
                                          + beta[d:, 1:] - log_probability)
                    grad_label[:count] -= posterior
                    grad_duration[:count, :-1, i] -= posterior
                if d > 0 and time_steps - d >= 0:
                    t = time_steps - d
                    posterior = torch.exp(alpha[t, -1] + blank[t, -1] + duration[t, -1, i] - log_probability)
                    grad_blank[t, -1] -= posterior
                    grad_duration[t, -1, i] -= posterior
            scale = 1.0 / (states - 1)
            ctx.save_for_backward(grad_blank * scale, grad_label * scale, grad_duration * scale)
            return -log_probability * scale

        @staticmethod
        def backward(ctx, grad_output):
            """Return gradients of the TDT objective with respect to blank, label, and duration log probabilities."""
            grad_blank, grad_label, grad_duration = ctx.saved_tensors
            return grad_blank * grad_output, grad_label * grad_output, grad_duration * grad_output

    return TDTDP.apply(blanks, label_log, durations)


def evaluate_full_dev(model, processor, rows, run, epoch, milestone, global_step):
    """Decode the configured Dev rows at a training milestone and save accuracy and empty-output metrics."""
    import torch
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    model.eval()
    tag = f"epoch{epoch}_eval{milestone}"
    pred_path = run / f"{tag}_predictions.jsonl"
    temp = run / f"{tag}_predictions.next.jsonl"
    normalizer = EnglishTextNormalizer()
    totals = [0., 0., 0., 0.]
    start = time.monotonic()
    suppress = list(range(model.config.vocab_size, model.config.vocab_size + len(model.config.durations)))
    with temp.open("w") as output, torch.inference_mode():
        for idx, row in enumerate(rows, 1):
            inputs = pilot.input_features(processor, row["audio_filepath"])
            generated = model.generate(**inputs, suppress_tokens=suppress)
            hyp = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
            refs = [normalizer.norm(row["text"], apply_markup=True, remove_parentheses=x)
                    for x in (False, True)]
            norm = normalize_text(hyp)
            we, wn = quick.score_pair(norm, refs)
            ce, cn = quick.score_pair(norm, refs, chars=True)
            totals = [a + b for a, b in zip(totals, (we, wn, ce, cn))]
            output.write(json.dumps({"id": row["id"], "speaker": row["speaker"], "hypothesis": hyp,
                                     "word_errors": we, "words": wn, "char_errors": ce, "chars": cn},
                                    ensure_ascii=False) + "\n")
            if idx % 500 == 0 or idx == len(rows):
                output.flush()
                elapsed = time.monotonic() - start
                emit(run, "dev_progress", epoch=epoch, milestone=milestone, step=global_step,
                     done=idx, total=len(rows), elapsed_seconds=round(elapsed, 1),
                     eta_seconds=round(elapsed / idx * (len(rows) - idx), 1))
    temp.replace(pred_path)
    metrics = {"epoch": epoch, "milestone": milestone, "step": global_step, "dev_utterances": len(rows),
               "word_errors": totals[0], "reference_words": totals[1], "char_errors": totals[2],
               "reference_chars": totals[3], "wer": totals[0] / totals[1], "cer": totals[2] / totals[3],
               "elapsed_seconds": round(time.monotonic() - start, 1),
               "scoring": "Dual-reference normalized quick score; not official sclite"}
    (run / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    emit(run, "dev_result", **metrics)
    return metrics


def save_checkpoint(model, optimizer, masters, run, step, epoch, position, metrics, completed_evals):
    """Save model, optimizer, FP32 master weights, progress, and evaluation metadata for reproducible resume."""
    import torch
    root = run / "checkpoints"
    root.mkdir(exist_ok=True)
    name = f"step-{step:07d}"
    temp = root / (name + ".next")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    model.save_pretrained(temp / "model", safe_serialization=True)
    torch.save({"optimizer": optimizer.state_dict(), "masters": [p.detach().cpu() for p in masters],
                "step": step, "epoch": epoch, "position": position,
                "completed_evals": completed_evals, "rng": random.getstate(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
               temp / "trainer.pt")
    (temp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    temp.replace(root / name)
    checkpoints = sorted((p for p in root.glob("step-*") if p.is_dir() and
                          re.fullmatch(r"step-\d+", p.name)), key=lambda p: int(p.name.split("-")[1]))
    scored = [(p, json.loads((p / "metrics.json").read_text()).get("wer")) for p in checkpoints]
    best = sorted((p for p, wer in scored if wer is not None),
                  key=lambda p: (json.loads((p / "metrics.json").read_text())["wer"], p.name))[:5]
    keep = {p.name for p in checkpoints[-5:]} | {p.name for p in best}
    for path in checkpoints:
        if path.name not in keep:
            shutil.rmtree(path)
    (run / "checkpoint_index.json").write_text(json.dumps({"latest": name, "best_wer":
        [{"checkpoint": p.name, "wer": json.loads((p / "metrics.json").read_text()).get("wer")}
         for p in best], "retained": sorted(keep)}, indent=2) + "\n")


def run_train(args):
    """Train or resume full model parameters with CPU FP32 master weights and checkpointed optimizer state."""
    import torch
    from transformers.optimization import Adafactor
    run = ROOT / args.run_dir
    if args.epochs != 2 or args.batch_size != 1:
        raise ValueError("This experiment is fixed at 2 epochs and batch size 1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    train_rows = rows_from_manifest("train")
    dev_rows = rows_from_manifest("dev")
    if not train_rows or not dev_rows:
        raise RuntimeError("Both complete train and dev manifests are required")
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if not args.stop_after and gpu_gb < 16 and any(row["duration"] > 120 for row in train_rows):
        raise RuntimeError(
            f"Full-data preflight failed: {gpu_gb:.1f} GiB GPU cannot backpropagate through the "
            "longest labeled clips even with chunked TDT and silence compaction. "
            "A 180-second/1,618-character sample OOMed on this 6 GB GPU; use a larger GPU "
            "(at least 16 GB, preferably 24 GB) or authorize a changed data policy."
        )
    run.mkdir(parents=True, exist_ok=True)
    model, processor = load_model()
    gpu_params = [p for p in model.parameters() if p.requires_grad]
    masters = [torch.nn.Parameter(p.detach().float().cpu()) for p in gpu_params]
    optimizer = Adafactor(masters, lr=args.lr, scale_parameter=False, relative_step=False,
                          warmup_init=False, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_rows)
    steps_per_epoch = len(train_rows)
    boundaries = {math.ceil(steps_per_epoch * i / 3): i for i in (1, 2, 3)}
    config = {"model": str(ROOT / "parakeet-ultra"), "method": "full-weight BF16 GPU + FP32 CPU master Adafactor",
              "gradient_checkpointing": True, "batch_size": 1, "epochs": 2,
              "train_recordings": len(train_rows), "dev_recordings": len(dev_rows),
              "total_steps": total_steps, "eval_positions_each_epoch": sorted(boundaries),
              "trainable_parameters": sum(p.numel() for p in gpu_params), **vars(args)}
    config_path = run / "config.json"
    if config_path.exists() and not args.resume:
        raise RuntimeError(f"Run already exists: {run}; specify --resume")
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    else:
        old = json.loads(config_path.read_text())
        for key in ("train_recordings", "dev_recordings", "lr", "seed", "checkpoint_every"):
            if config[key] != old[key]:
                raise RuntimeError(f"Resume configuration changed: {key}")
    start_epoch, start_position, step, completed_evals = 1, 0, 0, []
    if args.resume:
        index = json.loads((run / "checkpoint_index.json").read_text())
        checkpoint = run / "checkpoints" / index["latest"]
        state = torch.load(checkpoint / "trainer.pt", map_location="cpu", weights_only=False)
        from safetensors.torch import load_file
        weights = load_file(checkpoint / "model" / "model.safetensors", device="cpu")
        model.load_state_dict(weights, strict=True)
        optimizer.load_state_dict(state["optimizer"])
        for master, saved in zip(masters, state["masters"]):
            master.data.copy_(saved)
        start_epoch, start_position, step = state["epoch"], state["position"], state["step"]
        completed_evals = state["completed_evals"]
        random.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        emit(run, "resumed", step=step, epoch=start_epoch, position=start_position)
    emit(run, "run_started", **config)
    begun = time.monotonic()
    recent_seconds = []
    for epoch in range(start_epoch, 3):
        order = list(range(len(train_rows)))
        random.Random(args.seed + epoch).shuffle(order)
        position0 = start_position if epoch == start_epoch else 0
        for position in range(position0 + 1, steps_per_epoch + 1):
            row = train_rows[order[position - 1]]
            training_mode(model)
            model.zero_grad(set_to_none=True)
            started = time.monotonic()
            try:
                loss, effective_seconds = train_step(model, processor, row)
            except torch.cuda.OutOfMemoryError as exc:
                emit(run, "fatal_oom", step=step + 1, id=row["id"], duration=row["duration"])
                raise RuntimeError("CUDA OOM: full-data training stopped; no utterance silently skipped") from exc
            norm = float(torch.nn.utils.clip_grad_norm_(gpu_params, args.clip_norm, error_if_nonfinite=True))
            for gpu, master in zip(gpu_params, masters):
                master.grad = gpu.grad.detach().float().cpu() if gpu.grad is not None else None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for gpu, master in zip(gpu_params, masters):
                    gpu.copy_(master.to(device="cuda", dtype=gpu.dtype))
            step += 1
            elapsed_step = time.monotonic() - started
            recent_seconds.append(elapsed_step)
            if len(recent_seconds) > 100:
                recent_seconds.pop(0)
            if step == 1 or step % args.log_every == 0 or position in boundaries:
                avg = sum(recent_seconds) / len(recent_seconds)
                emit(run, "train_step", epoch=epoch, position=position, step=step, total_steps=total_steps,
                     loss=loss, grad_norm=norm, lr=args.lr, duration_seconds=row["duration"],
                     effective_seconds=round(effective_seconds, 2),
                     step_seconds=round(elapsed_step, 2), elapsed_seconds=round(time.monotonic() - begun, 1),
                     eta_training_seconds=round(avg * (total_steps - step)),
                     eta_training_utc=datetime.fromtimestamp(time.time() + avg * (total_steps - step),
                                                              timezone.utc).isoformat(),
                     peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3))
            if args.stop_after and step >= args.stop_after:
                save_checkpoint(model, optimizer, masters, run, step, epoch, position,
                                {"step": step, "wer": None}, completed_evals)
                emit(run, "smoke_stop", step=step)
                return
            if position in boundaries:
                milestone = boundaries[position]
                metrics = evaluate_full_dev(model, processor, dev_rows, run, epoch, milestone, step)
                completed_evals.append({"epoch": epoch, "milestone": milestone, "step": step,
                                        "wer": metrics["wer"], "cer": metrics["cer"]})
                next_epoch, next_position = (epoch + 1, 0) if position == steps_per_epoch else (epoch, position)
                save_checkpoint(model, optimizer, masters, run, step, next_epoch, next_position,
                                metrics, completed_evals)
                emit(run, "checkpoint_saved", step=step, completed_evaluations=len(completed_evals))
            elif step % args.checkpoint_every == 0:
                save_checkpoint(model, optimizer, masters, run, step, epoch, position,
                                {"step": step, "wer": None}, completed_evals)
                emit(run, "checkpoint_saved", step=step, completed_evaluations=len(completed_evals))
    emit(run, "run_complete", step=step, completed_evaluations=len(completed_evals))


def main():
    """Dispatch full-data manifest preparation or full Parakeet training from command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--run-dir", default="finetuning_runs/ultra_full_2epoch")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=0, help="Smoke-test stop after N updates; 0 runs both full epochs")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
