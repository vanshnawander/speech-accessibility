"""Checkpoint retention and monitoring for the isolated Qwen Modal trainer."""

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
import json
import math
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


def retained_checkpoints(entries, keep_best=5):
    """Retain the lowest-loss checkpoints and latest optimizer state."""
    if keep_best < 1:
        raise ValueError("At least one best checkpoint must be retained")
    if not entries:
        return set()
    for entry in entries:
        if entry["step"] < 1 or not math.isfinite(entry["loss"]):
            raise ValueError("Checkpoint step or validation loss is invalid")
    ranked = sorted(entries, key=lambda x:(x["loss"], -x["step"]))
    return {x["step"] for x in ranked[:keep_best]} | {max(x["step"] for x in entries)}


def validate_resume_config(previous, current):
    """Permit hardware migration while keeping optimization and data identical."""
    # GPU and Dev reporting frequency do not change optimizer updates.
    allowed = {"gpu", "dev_every"}
    old = {k:v for k,v in previous.items() if k not in allowed}
    new = {k:v for k,v in current.items() if k not in allowed}
    if old != new:
        raise RuntimeError("Qwen resume configuration or dataset changed")


def latest_complete_checkpoint(root):
    """Ignore a save interrupted before model/optimizer/monitor were complete."""
    root = Path(root)
    candidates = []
    for path in root.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if not match or not path.is_dir() or path.is_symlink():
            continue
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt",
                    "rng_state.pth", "monitor_state.json", "config.json")
        if any(not (path/name).is_file() or (path/name).stat().st_size == 0 for name in required):
            continue
        index = path / "model.safetensors.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards or any(Path(name).name != name for name in shards):
                raise RuntimeError("Checkpoint has an invalid weight shard index")
        else:
            shards = {"model.safetensors"}
        if any(not (path/name).is_file() or (path/name).stat().st_size == 0 for name in shards):
            continue
        step = int(match.group(1))
        state = json.loads((path / "trainer_state.json").read_text())
        monitor = json.loads((path / "monitor_state.json").read_text())
        if state["global_step"] != step or monitor["step"] != step:
            raise RuntimeError("Checkpoint step and monitoring state disagree")
        candidates.append((step, path))
    if not candidates:
        raise RuntimeError("No complete resumable Qwen checkpoint is available")
    return max(candidates, key=lambda x:x[0])[1]


def make_controls(base_trainer, wrapper, output_dir, max_run_seconds, commit):
    """Create Trainer retention and monitoring hooks for Dev decoding, loss EMA logging, timed stops, and volume commits."""
    import torch
    from transformers import TrainerCallback
    output_dir = Path(output_dir)

    class RetainingTrainer(base_trainer):
        """Keep the five lowest heldout-loss checkpoints plus the latest complete resume checkpoint."""
        def _rotate_checkpoints(self, use_mtime=False, output_dir=None):
            """Delete only checkpoints outside the best-loss set and latest resume step, then write a retention report."""
            root = Path(output_dir or self.args.output_dir)
            entries = []
            for path in root.glob("checkpoint-*"):
                match = re.fullmatch(r"checkpoint-(\d+)", path.name)
                if not match or not path.is_dir():
                    continue
                if path.is_symlink() or path.resolve().parent != root.resolve():
                    raise RuntimeError("Checkpoint path is outside the run directory")
                step = int(match.group(1))
                state = json.loads((path / "trainer_state.json").read_text())
                values = [r["eval_loss"] for r in state["log_history"]
                          if r.get("step") == step and "eval_loss" in r]
                if not values:
                    raise RuntimeError(f"Checkpoint {path} has no matching validation score")
                entries.append({"step":step, "loss":values[-1], "path":str(path)})
            keep = retained_checkpoints(entries, 5)
            for entry in entries:
                if entry["step"] not in keep:
                    shutil.rmtree(entry["path"])
            kept = sorted((e for e in entries if e["step"] in keep), key=lambda x:x["loss"])
            report = {"policy":"five best heldout-loss checkpoints plus latest resume",
                      "latest_step":max(keep) if keep else None, "retained":kept}
            temporary = root / "checkpoint_retention.next.json"
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(root / "checkpoint_retention.json")

    class Monitor(TrainerCallback):
        """Persist loss smoothing, ETA, Dev metrics, and resume metadata through Trainer callbacks."""
        def __init__(self):
            """Initialize run timing, resume-step tracking, and the scalar training-loss EMA."""
            self.started = None
            self.start_step = 0
            self.ema = None

        def on_train_begin(self, args, state, control, **kwargs):
            """Restore checkpoint monitoring state, reconcile progress logs, and evaluate the resumed model before updates."""
            self.started = time.monotonic()
            self.start_step = state.global_step
            monitor = output_dir / f"checkpoint-{self.start_step}" / "monitor_state.json"
            if self.start_step and monitor.is_file():
                self.ema = json.loads(monitor.read_text()).get("train_loss_ema")
            progress = output_dir / "progress.jsonl"
            if self.start_step and progress.is_file():
                lines = progress.read_text().splitlines(keepends=True)
                kept, tail = [], []
                for line in lines:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        tail.append(line)
                        continue
                    (kept if record["step"] <= self.start_step else tail).append(line)
                if tail:
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    (output_dir / f"interrupted_progress_{stamp}.jsonl").write_text("".join(tail))
                    pending = output_dir / "progress.next.jsonl"
                    pending.write_text("".join(kept)); pending.replace(progress)
            if self.start_step:
                scores = decode_dev(wrapper, output_dir, f"resume_step{self.start_step:06d}")
                record = {"step":self.start_step, "event":"resume_evaluation_metrics",
                          "dev_wer":scores["wer"], "dev_cer":scores["cer"],
                          "dev_records":scores["n_utts"]}
                with (output_dir / "eval_metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record)+"\n")
                print(json.dumps(record), flush=True)
                commit()
                # The startup audit is not an optimizer update for ETA purposes.
                self.started = time.monotonic()
            print(json.dumps({"event":"qwen_training_started", "gpu":torch.cuda.get_device_name(0),
                              "start_step":state.global_step, "target_steps":state.max_steps,
                              "microbatch":args.per_device_train_batch_size,
                              "accumulation":args.gradient_accumulation_steps,
                              "effective_batch":args.per_device_train_batch_size * args.gradient_accumulation_steps}), flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            """Validate finite loss statistics, update the scalar loss EMA, and append ETA and peak-memory progress."""
            logs = logs or {}
            for key in ("loss", "grad_norm", "eval_loss"):
                if key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(f"Nonfinite {key} at step {state.global_step}")
            if "loss" not in logs:
                return
            self.ema = logs["loss"] if self.ema is None else .95 * self.ema + .05 * logs["loss"]
            elapsed = time.monotonic() - self.started
            completed = state.global_step - self.start_step
            remaining = round(elapsed / completed * (state.max_steps - state.global_step))
            record = {**logs, "step":state.global_step, "train_loss_ema":self.ema,
                      "peak_gpu_gb":torch.cuda.max_memory_allocated()/1e9,
                      "eta_seconds":remaining,
                      "estimated_finish_utc":(datetime.now(timezone.utc)+timedelta(seconds=remaining)).isoformat()}
            with (output_dir / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)

        def on_step_end(self, args, state, control, **kwargs):
            """Request evaluation, checkpoint save, and a clean training stop when the configured run time is reached."""
            if max_run_seconds and time.monotonic() - self.started >= max_run_seconds:
                control.should_training_stop = True
                control.should_evaluate = True
                control.should_save = True
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            """Require finite heldout loss and log Dev WER/CER for the current training step."""
            loss = (metrics or {}).get("eval_loss")
            if loss is None or not math.isfinite(loss):
                raise RuntimeError("Heldout evaluation did not produce a finite loss")
            if state.global_step:
                scores = decode_dev(wrapper, output_dir, f"step{state.global_step:06d}")
                record = {"step":state.global_step, "validation_loss":loss,
                          "dev_wer":scores["wer"], "dev_cer":scores["cer"],
                          "dev_records":scores["n_utts"]}
                with (output_dir / "eval_metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record)+"\n")
                print(json.dumps({"event":"evaluation_metrics", **record}), flush=True)
            return control

        def on_save(self, args, state, control, **kwargs):
            # Keep the monitoring EMA with this specific resumable checkpoint.
            """Save the scalar loss EMA beside the resumable checkpoint and commit the Modal volume."""
            payload = {"step":state.global_step, "train_loss_ema":self.ema}
            (output_dir / f"checkpoint-{state.global_step}" / "monitor_state.json").write_text(json.dumps(payload))
            (output_dir / "monitor_state.json").write_text(json.dumps(payload))
            commit()
            return control

    return RetainingTrainer, Monitor()


def decode_dev(wrapper, output_dir, label):
    """The same Dev-200 normalization used by both model candidates."""
    import torch
    import quick_dev_eval as quick
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    output_dir = Path(output_dir)
    sample = Path("/runs/main/quick_dev_results/dev_200.csv")
    with sample.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200:
        raise RuntimeError("Expected exactly 200 Dev recordings")
    normalizer = EnglishTextNormalizer()
    totals = [0., 0., 0., 0.]
    details = []
    old_padding = wrapper.processor.tokenizer.padding_side
    was_training = wrapper.model.training
    wrapper.processor.tokenizer.padding_side = "left"
    wrapper.model.eval()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for begin in range(0, 200, 4):
                batch = rows[begin:begin+4]
                predictions = wrapper.transcribe(audio=[r["audio_filepath"] for r in batch],
                                                  language=["English"] * len(batch))
                if len(predictions) != len(batch):
                    raise RuntimeError("Qwen returned the wrong number of Dev predictions")
                for row, prediction in zip(batch, predictions):
                    hyp = prediction.text.strip()
                    refs = [normalizer.norm(row["text"], apply_markup=True, remove_parentheses=x)
                            for x in (False, True)]
                    we, wn = quick.score_pair(normalize_text(hyp), refs)
                    ce, cn = quick.score_pair(normalize_text(hyp), refs, chars=True)
                    totals = [a+b for a,b in zip(totals, (we, wn, ce, cn))]
                    details.append({**row, "raw_hypos":hyp, "word_errors":we,
                                    "words":wn, "char_errors":ce, "chars":cn})
    finally:
        wrapper.processor.tokenizer.padding_side = old_padding
        wrapper.model.train(was_training)
    with (output_dir / f"{label}_dev_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    result = {"n_utts":200, "wer":totals[0]/totals[1], "cer":totals[2]/totals[3],
              "scoring":"Same quick-dev dual-reference clipped score; not official sclite scoring"}
    (output_dir / f"{label}_dev_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"event":"dev_evaluation", "label":label, **result}), flush=True)
    return result
