"""Short streaming-model LoRA experiment with fixed held-out and Dev samples."""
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
import time
import wave
from pathlib import Path

MODEL = Path("/stream_model/nemotron-speech-streaming-en-0.6b")
DATA = Path("/runs/main")
RUN = Path("/runs/experiments/nemotron_streaming_lora_r16_v3")


def digest(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_audio(path):
    """Load normalized float32 audio from a validated mono 16 kHz PCM16 WAV."""
    import numpy as np
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected PCM16 16 kHz mono: {path}")
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def train_rows(name, processor):
    """Tokenize prepared train or validation rows and retain records within streaming RNNT training limits."""
    rows = [json.loads(line) for line in (DATA / f"finetuning_data/{name}.jsonl").read_text().splitlines()]
    result = []
    for row in rows:
        tokens = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if 0 < len(tokens) <= 80 and 0 < float(row["duration"]) <= 12:
            result.append({**row, "tokens": tokens})
    return result


def dev_rows(smoke):
    """Load the fixed 200-record Dev sample or the requested smoke subset."""
    with (DATA / "quick_dev_results/dev_200.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise RuntimeError("Expected fixed 200-record Dev sample")
    return rows[:8] if smoke else rows


def loss_for(model, processor, row):
    """Compute native RNNT loss for one record with the configured decoder inputs."""
    import torch
    from transformers.loss.loss_rnnt import rnnt_loss
    audio = read_audio(row["audio_filepath"])
    features = processor(audio, sampling_rate=16000, return_tensors="pt")
    features = features.to("cuda").to(dtype=torch.bfloat16)
    labels = torch.tensor([row["tokens"]], dtype=torch.long, device="cuda")
    start = torch.full((1, 1), model.config.blank_token_id,
                       dtype=torch.long, device="cuda")
    decoder_ids = torch.cat([start, labels], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Transformers 5.16.1 does not register an RNNT loss for this model.
        # Use its exact encoder/joint outputs with the shared Parakeet RNNT loss.
        encoder = model.get_base_model().get_audio_features(**features)
        output = model(encoder_outputs=encoder, decoder_input_ids=decoder_ids)
    lengths = encoder.attention_mask.sum(-1)
    return rnnt_loss(output.logits[:, :int(lengths.max())], labels,
                     lengths, torch.tensor([labels.shape[1]], device="cuda"),
                     model.config.blank_token_id, reduction="mean_volume")


def evaluate_loss(model, processor, rows):
    """Measure heldout RNNT loss without updating LoRA parameters."""
    import torch
    model.eval()
    with torch.no_grad():
        values = [float(loss_for(model, processor, row)) for row in rows]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError("Nonfinite held-out RNNT loss")
    return sum(values) / len(values)


def evaluate_dev(model, processor, rows):
    """Decode selected Dev records and aggregate quick normalized WER/CER."""
    import torch
    import quick_dev_eval as quick
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    model.eval()
    normalizer = EnglishTextNormalizer()
    totals = [0.0, 0.0, 0.0, 0.0]
    predictions = []
    with torch.inference_mode():
        for row in rows:
            path = Path("/prepared") / row["audio_filepath"]
            features = processor(read_audio(path), sampling_rate=16000,
                                 return_tensors="pt").to("cuda").to(dtype=torch.bfloat16)
            output = model.generate(**features, return_dict_in_generate=True)
            text = processor.decode(output.sequences[0], skip_special_tokens=True).strip()
            refs = [normalizer.norm(row["text"], apply_markup=True, remove_parentheses=value)
                    for value in (False, True)]
            norm = normalize_text(text)
            we, wn = quick.score_pair(norm, refs)
            ce, cn = quick.score_pair(norm, refs, chars=True)
            totals = [x + y for x, y in zip(totals, (we, wn, ce, cn))]
            predictions.append({"id": row["id"], "raw_hypos": text})
    return {"records": len(rows), "wer": totals[0] / totals[1],
            "cer": totals[2] / totals[3], "predictions": predictions,
            "scoring": "quick dual-reference normalization; not official sclite"}


def experiment(commit, steps=300, smoke=False):
    """Train streaming RNNT LoRA with evaluation and checkpoint commits, returning the experiment summary."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForRNNT, AutoProcessor
    import finetune_parakeet as ft

    if steps < 1 or steps > 1000:
        raise ValueError("Bounded experiment supports 1-1000 steps")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected L40S GPU")
    staged = json.loads((MODEL / "stage_report.json").read_text())
    for name, expected in staged["sha256"].items():
        if digest(MODEL / name) != expected:
            raise RuntimeError(f"Staged model changed: {name}")
    torch.set_num_threads(8)
    torch.manual_seed(42)
    random.seed(42)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    processor.set_num_lookahead_tokens(6)
    model = AutoModelForRNNT.from_pretrained(str(MODEL), local_files_only=True,
                                             dtype=torch.bfloat16).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32,
                                             lora_dropout=0.05,
                                             target_modules=["q_proj", "v_proj"], bias="none"))
    model.eval()
    train = train_rows("train", processor)
    heldout = train_rows("validation", processor)
    if len(train) < 1000 or len(heldout) < 200:
        raise RuntimeError("Insufficient train or held-out rows")
    heldout = heldout[:5] if smoke else heldout[:200]
    dev = dev_rows(smoke)
    location = RUN / ("smoke" if smoke else "main")
    if location.exists() and any(location.iterdir()):
        raise RuntimeError(f"Experiment already exists: {location}")
    location.mkdir(parents=True)
    config = {"repo": staged["repo_id"], "source_sha256": staged["sha256"],
              "train_manifest_sha256": digest(DATA / "finetuning_data/train.jsonl"),
              "validation_manifest_sha256": digest(DATA / "finetuning_data/validation.jsonl"),
              "dev_manifest_sha256": digest(DATA / "quick_dev_results/dev_200.csv"),
              "steps": steps, "train_records": len(train),
              "heldout_records": len(heldout), "dev_records": len(dev),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "method": "encoder q/v LoRA r16 alpha32", "lr": 1e-4,
              "batch_size": 1, "lookahead_tokens": 6,
              "eval_every": 1 if smoke else 50,
              "gpu": torch.cuda.get_device_name()}
    (location / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"event": "setup", **config}), flush=True)
    baseline_loss = evaluate_loss(model, processor, heldout)
    baseline_dev = evaluate_dev(model, processor, dev)
    (location / "baseline_dev.json").write_text(json.dumps(baseline_dev, indent=2) + "\n")
    commit()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["lr"], weight_decay=0.01)
    train = ft.training_order(train, 42, 1)
    best_loss, best_step, bad_evals = baseline_loss, 0, 0
    started = time.monotonic()
    log = []
    for step in range(1, steps + 1):
        # The frozen encoder's stochastic layers caused unstable ASR loss in
        # the Ultra pilot. eval() still permits LoRA gradients.
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        lr = ft.cosine_learning_rate(step, config["lr"],
                                     min(10, max(1, steps // 10)),
                                     max(steps, 2), 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        row = train[(step - 1) % len(train)]
        loss = loss_for(model, processor, row)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite RNNT loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                               1.0, error_if_nonfinite=True)
        optimizer.step()
        event = {"step": step, "loss": float(loss.detach()), "grad_norm": float(norm),
                 "lr": lr, "elapsed_seconds": time.monotonic() - started,
                 "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        if step % config["eval_every"] == 0 or step == steps:
            current = evaluate_loss(model, processor, heldout)
            event["heldout_loss"] = current
            if current < best_loss:
                best_loss, best_step, bad_evals = current, step, 0
                if not smoke:
                    model.save_pretrained(str(location / "best_adapter"))
                    commit()
            else:
                bad_evals += 1
            event["best_heldout_loss"] = best_loss
            event["bad_evals"] = bad_evals
        log.append(event)
        with (location / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if step <= 3 or step % 10 == 0 or "heldout_loss" in event:
            print(json.dumps(event), flush=True)
        if not smoke and bad_evals >= 3:
            print(json.dumps({"event": "early_stop", "step": step}), flush=True)
            break
    model.save_pretrained(str(location / "last_adapter"))
    final_dev = evaluate_dev(model, processor, dev)
    (location / "last_dev.json").write_text(json.dumps(final_dev, indent=2) + "\n")
    if best_step and not smoke:
        from peft import PeftModel
        base = AutoModelForRNNT.from_pretrained(str(MODEL), local_files_only=True,
                                                 dtype=torch.bfloat16).to("cuda")
        best_model = PeftModel.from_pretrained(base, str(location / "best_adapter"),
                                               is_trainable=False).eval()
        best_dev = evaluate_dev(best_model, processor, dev)
    else:
        best_dev = baseline_dev
    (location / "best_dev.json").write_text(json.dumps(best_dev, indent=2) + "\n")
    result = {"smoke": smoke, "completed_steps": len(log), "best_step": best_step,
              "baseline_heldout_loss": baseline_loss, "best_heldout_loss": best_loss,
              "baseline_dev": {k: v for k, v in baseline_dev.items() if k != "predictions"},
              "best_dev": {k: v for k, v in best_dev.items() if k != "predictions"},
              "last_dev": {k: v for k, v in final_dev.items() if k != "predictions"},
              "peak_gpu_gb": max(item["peak_gpu_gb"] for item in log)}
    (location / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    commit()
    return result
