"""Stage, evaluate, and fully train Qwen3-ASR-1.7B on the SAPC2 Modal volumes."""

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
from pathlib import Path

import modal


HERE = _PROJECT_ROOT
MODEL = Path("/models/qwen3-asr-1.7b")
PREPARED = Path("/prepared")
RUNS = Path("/runs")
REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
WEIGHTS = {
    "model-00001-of-00002.safetensors": 4_220_320_824,
    "model-00002-of-00002.safetensors": 478_200_688,
}

app = modal.App("sapc2-qwen3-asr")
model_volume = modal.Volume.from_name("sapc2-qwen3-asr-model", create_if_missing=True)
prepared_volume = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
runs_volume = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub==1.28.0")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1", "transformers==4.57.6", "qwen-asr==0.0.6",
        "accelerate==1.12.0", "numpy==2.2.6", "librosa==0.11.0",
        "soundfile==0.13.1", "huggingface-hub==0.36.0",
        "datasets==5.0.1",
    )
    .env({"PYTHONPATH": "/app:/app/SAPC-template/utils", "HF_HUB_OFFLINE": "1"})
    .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
    .add_local_file(HERE / 'scripts/training/qwen3_asr_sft_upstream.py', "/app/qwen3_asr_sft_upstream.py")
    .add_local_file(HERE / 'scripts/training/qwen_training_controls.py', "/app/qwen_training_controls.py")
    .add_local_dir(HERE / "SAPC-template/utils", "/app/SAPC-template/utils")
)


def require_model() -> None:
    """Require the pinned Qwen checkpoint shards, tokenizer files, and verified revision marker."""
    for name, size in WEIGHTS.items():
        path = MODEL / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"Missing or truncated Qwen3-ASR checkpoint shard: {path}")
    for name in ("config.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "preprocessor_config.json",
                 "model.safetensors.index.json"):
        if not (MODEL / name).is_file():
            raise RuntimeError(f"Missing Qwen3-ASR model file: {name}")
    marker = MODEL / "sapc_download_complete.json"
    if not marker.is_file() or json.loads(marker.read_text()).get("revision") != REVISION:
        raise RuntimeError("Qwen3-ASR checkpoint revision is not verified")


@app.function(
    image=download_image,
    volumes={str(MODEL.parent): model_volume},
    cpu=4, memory=8192, timeout=3600,
)
def stage_model() -> dict:
    """Download and verify the pinned Qwen3-ASR checkpoint before committing its model volume."""
    from huggingface_hub import snapshot_download

    MODEL.mkdir(parents=True, exist_ok=True)
    snapshot_download("Qwen/Qwen3-ASR-1.7B", revision=REVISION,
                      local_dir=str(MODEL))
    # Verify the large files before publishing a completion marker.
    for name, size in WEIGHTS.items():
        actual = (MODEL / name).stat().st_size
        if actual != size:
            raise RuntimeError(f"Unexpected size for {name}: {actual}")
    for name in ("config.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "preprocessor_config.json",
                 "model.safetensors.index.json"):
        if not (MODEL / name).is_file():
            raise RuntimeError(f"Missing Qwen3-ASR model file: {name}")
    marker = MODEL / "sapc_download_complete.json"
    marker.write_text(json.dumps({"repo": "Qwen/Qwen3-ASR-1.7B",
                                  "revision": REVISION, "weights": WEIGHTS}, indent=2) + "\n")
    model_volume.commit()
    result = {"revision": REVISION, "weights_bytes": sum(WEIGHTS.values()),
              "model_path": str(MODEL)}
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=gpu_image, gpu="L40S",
    volumes={str(MODEL.parent): model_volume, str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=12, memory=65536, timeout=24*60*60,
)
def train_full(resume: bool = False, steps: int = 9000, run_name: str = "full_main_v2") -> dict:
    """Full Qwen adaptation with FP32 master weights and five best checkpoints."""
    import subprocess
    import sys
    import torch
    from qwen_training_controls import latest_complete_checkpoint, validate_resume_config
    require_model()
    data = RUNS / "model_candidates/qwen3_asr_1_7b/data"
    summary = json.loads((data / "summary.json").read_text())
    if summary.get("validation_rows") != 200 or summary.get("target_format") != "language English<asr_text>{transcript}":
        raise RuntimeError("Qwen manifests do not have the required heldout size/target format")
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Specify a simple Qwen run name")
    output = RUNS / "model_candidates/qwen3_asr_1_7b" / run_name
    if output.exists() and not resume:
        raise RuntimeError("Full run exists; resume it rather than replacing its checkpoints")
    resume_checkpoint = latest_complete_checkpoint(output) if resume else None
    if steps != 9000:
        raise ValueError("Keep the full-run cosine schedule fixed at 9000 updates")
    output.mkdir(parents=True, exist_ok=True)
    config = {"model": "Qwen/Qwen3-ASR-1.7B", "revision":REVISION,
              "gpu":torch.cuda.get_device_name(0), "microbatch":8, "accumulation":4,
              "effective_batch":32, "lr":2e-5, "steps":steps,
              "scheduler":"cosine", "warmup_ratio":.02,
              "master_weights":"float32", "autocast":"bfloat16",
              "gradient_checkpointing":True, "validation_records":200,
              "eval_save_every":100, "dev_records":200, "dev_every":100,
              "checkpoint_policy":"five best validation checkpoints plus latest resume",
              "manifest_sha256":{name:hashlib.sha256((data/name).read_bytes()).hexdigest()
                                  for name in ("train.jsonl", "validation.jsonl")}}
    config_path = output / "run_config.json"
    if resume:
        previous = json.loads(config_path.read_text())
        validate_resume_config(previous, config)
    else:
        config_path.write_text(json.dumps(config, indent=2)+"\n")
    from datetime import datetime, timezone
    with (output / "hardware_history.jsonl").open("a") as history:
        history.write(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),
                                  "gpu":config["gpu"], "dev_every":config["dev_every"],
                                  "resume_checkpoint":str(resume_checkpoint)
                                  if resume_checkpoint else None})+"\n")
    (output / "active_config.json").write_text(json.dumps(config, indent=2)+"\n")
    runs_volume.commit()
    print(json.dumps({"event":"gpu_ready", **config}), flush=True)
    command = [sys.executable, "/app/qwen3_asr_sft_upstream.py",
               "--model_path", str(MODEL), "--train_file", str(data/"train.jsonl"),
               "--eval_file", str(data/"validation.jsonl"), "--output_dir", str(output),
               "--batch_size", "8", "--grad_acc", "4", "--max_steps", str(steps),
               "--lr", "2e-5", "--log_steps", "1", "--eval_batch_size", "2",
               "--lr_scheduler_type", "cosine", "--warmup_ratio", ".02",
               "--save_strategy", "steps", "--save_steps", "100",
               "--num_workers", "4", "--pin_memory", "1", "--persistent_workers", "1",
               "--gradient_checkpointing", "1", "--full_run", "1", "--full_precision", "1"]
    if resume:
        command += ["--resume_from", str(resume_checkpoint)]
    with (output/"console.log").open("a") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line);log.flush();print(line,end="",flush=True)
        exit_code = process.wait()
    runs_volume.commit()
    if exit_code:
        raise RuntimeError(f"Qwen full training failed with exit {exit_code}; checkpoints are preserved")
    result = {"exit_code":exit_code, "output":str(output), "gpu":config["gpu"]}
    (output/"run_result.json").write_text(json.dumps(result,indent=2)+"\n")
    runs_volume.commit()
    return result


@app.function(
    image=download_image,
    volumes={str(PREPARED): prepared_volume, str(RUNS): runs_volume},
    cpu=4, memory=8192, timeout=1800,
)
def prepare_training_data() -> dict:
    """Reformat the same speaker-disjoint Train/validation manifests for Qwen."""
    source = RUNS / "main/finetuning_data"
    target = RUNS / "model_candidates/qwen3_asr_1_7b/data"
    target.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
    val_rows = [json.loads(line) for line in (source / "validation.jsonl").read_text().splitlines()]
    if len(train_rows) < 280_000 or len(val_rows) != 200:
        raise RuntimeError("Unexpected prepared Train or heldout size")
    if {row["speaker"] for row in train_rows} & {row["speaker"] for row in val_rows}:
        raise RuntimeError("Qwen training and validation speakers overlap")

    def key(row: dict) -> str:
        """Hash the recording identifier for deterministic Qwen evaluation or training sample selection."""
        return hashlib.sha256(f"sapc-qwen-smoke:{row['id']}".encode()).hexdigest()

    def write(name: str, rows: list[dict]) -> None:
        """Persist the prepared Qwen split records to their requested manifest file."""
        path = target / name
        pending = target / f"{name}.next"
        with pending.open("w") as stream:
            for row in rows:
                stream.write(json.dumps({"audio": row["audio_filepath"],
                                         "text": "language English<asr_text>" + row["text"],
                                         "prompt": ""},
                                        ensure_ascii=False) + "\n")
        pending.replace(path)

    write("train.jsonl", train_rows)
    write("validation.jsonl", val_rows)
    write("smoke_train.jsonl", sorted(train_rows, key=key)[:8])
    write("smoke_validation.jsonl", sorted(val_rows, key=key)[:8])
    for row in sorted(train_rows, key=key)[:8] + sorted(val_rows, key=key)[:8]:
        if not Path(row["audio_filepath"]).is_file():
            raise RuntimeError(f"Missing smoke audio: {row['audio_filepath']}")
    summary = {"train_rows": len(train_rows), "validation_rows": len(val_rows),
               "smoke_train_rows": 8, "smoke_validation_rows": 8,
               "train_speakers": len({row["speaker"] for row in train_rows}),
               "validation_speakers": len({row["speaker"] for row in val_rows})}
    summary["target_format"] = "language English<asr_text>{transcript}"
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    runs_volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=gpu_image,
    gpu="L40S",
    volumes={str(MODEL.parent): model_volume, str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=8, memory=32768, timeout=3600,
)
def evaluate(limit: int = 5) -> dict:
    """Measure Qwen baseline WER/CER on a deterministic Modal Dev sample without training."""
    import torch
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    from qwen_asr import Qwen3ASRModel
    import quick_dev_eval as quick

    if limit not in (5, 200):
        raise ValueError("Use 5 recordings for smoke or 200 for full Dev evaluation")
    require_model()
    sample = RUNS / "main/quick_dev_results/dev_200.csv"
    with sample.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200 or any(not Path(row["audio_filepath"]).is_file()
                                   for row in rows[:limit]):
        raise RuntimeError("Prepared 200-recording Dev sample is incomplete")
    rows = rows[:limit]

    model = Qwen3ASRModel.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=4, max_new_tokens=256,
    )
    normalizer = EnglishTextNormalizer()
    totals = [0.0, 0.0, 0.0, 0.0]
    details = []
    for begin in range(0, len(rows), 4):
        batch = rows[begin:begin + 4]
        outputs = model.transcribe(
            audio=[row["audio_filepath"] for row in batch],
            language=["English"] * len(batch),
        )
        if len(outputs) != len(batch):
            raise RuntimeError("Qwen3-ASR returned the wrong number of transcripts")
        for row, output in zip(batch, outputs):
            hyp = output.text.strip()
            references = [normalizer.norm(row["text"], apply_markup=True,
                                          remove_parentheses=remove)
                          for remove in (False, True)]
            normalized = normalize_text(hyp)
            we, wn = quick.score_pair(normalized, references)
            ce, cn = quick.score_pair(normalized, references, chars=True)
            totals = [old + new for old, new in zip(totals, (we, wn, ce, cn))]
            details.append({**row, "raw_hypos": hyp, "word_errors": we,
                            "words": wn, "char_errors": ce, "chars": cn})
        print(json.dumps({"processed": len(details), "total": len(rows),
                          "running_wer": totals[0] / totals[1],
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}),
              flush=True)

    result = {"model": "Qwen/Qwen3-ASR-1.7B", "revision": REVISION,
              "n_utts": len(details), "wer": totals[0] / totals[1],
              "cer": totals[2] / totals[3],
              "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
              "scoring": "Same quick-dev dual-reference clipped score; not official sclite scoring"}
    output = RUNS / "model_candidates/qwen3_asr_1_7b"
    output.mkdir(parents=True, exist_ok=True)
    label = "smoke_5" if limit == 5 else "baseline_dev_200"
    with (output / f"{label}_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    (output / f"{label}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    runs_volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=gpu_image,
    gpu="L40S",
    volumes={str(MODEL.parent): model_volume, str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=8, memory=32768, timeout=3600,
)
def train_smoke() -> dict:
    """Four bounded full-weight updates through Qwen's official trainer."""
    import subprocess
    import sys

    require_model()
    data = RUNS / "model_candidates/qwen3_asr_1_7b/data"
    if json.loads((data / "summary.json").read_text())["validation_rows"] != 200:
        raise RuntimeError("Qwen training manifests are not prepared")
    output = RUNS / "model_candidates/qwen3_asr_1_7b/full_smoke"
    if output.exists():
        raise RuntimeError(f"Smoke run already exists: {output}")
    output.mkdir(parents=True)
    command = [
        sys.executable, "/app/qwen3_asr_sft_upstream.py",
        "--model_path", str(MODEL),
        "--train_file", str(data / "smoke_train.jsonl"),
        "--eval_file", str(data / "smoke_validation.jsonl"),
        "--output_dir", str(output),
        "--batch_size", "1", "--grad_acc", "2", "--epochs", "1",
        "--max_steps", "4", "--eval_batch_size", "1",
        "--gradient_checkpointing", "1",
        "--lr", "2e-5", "--log_steps", "1",
        "--lr_scheduler_type", "cosine", "--warmup_ratio", "0.25",
        "--save_strategy", "no", "--save_steps", "2",
        "--num_workers", "0", "--pin_memory", "0",
        "--persistent_workers", "0",
    ]
    with (output / "console.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        result_code = process.wait()
    result = {"exit_code": result_code, "gpu": "L40S",
              "training": "full weights", "updates_expected": 4,
              "model_revision": REVISION}
    runs_volume.commit()
    if result_code:
        raise RuntimeError(f"Qwen full-weight training smoke failed: exit {result_code}")
    summary = json.loads((output / "training_summary.json").read_text())
    if summary["global_step"] != 4 or summary["trainable_parameters"] < 1_000_000_000:
        raise RuntimeError("Smoke did not perform four full-weight optimizer updates")
    losses = [r["loss"] for r in summary["log_history"] if "loss" in r]
    if len(losses) != 4 or any(not math.isfinite(v) for v in losses):
        raise RuntimeError("Smoke training losses are missing or nonfinite")
    import torch
    from qwen_asr import Qwen3ASRModel
    reloaded = Qwen3ASRModel.from_pretrained(
        str(output), dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=1, max_new_tokens=256,
    )
    heldout = json.loads((data / "smoke_validation.jsonl").read_text().splitlines()[0])
    prediction = reloaded.transcribe(audio=heldout["audio"], language="English")[0].text
    if not isinstance(prediction, str) or not prediction.strip():
        raise RuntimeError("Reloaded Qwen smoke checkpoint returned an empty transcript")
    result.update({"losses": losses, "trainable_parameters": summary["trainable_parameters"],
                   "peak_training_gpu_gb": summary["peak_gpu_gb"],
                   "checkpoint_reload_verified": True, "reload_prediction": prediction})
    (output / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n")
    runs_volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=gpu_image, gpu="L40S",
    volumes={str(MODEL.parent): model_volume, str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=8, memory=32768, timeout=900,
)
def audit_training() -> dict:
    """Check actual supervised tokens and direct baseline losses before scaling."""
    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen3_asr_sft_upstream import (DataCollatorForQwen3ASRFinetuning,
                                      make_preprocess_fn_prefix_only, patch_outer_forward)
    wrapper = Qwen3ASRModel.from_pretrained(str(MODEL), dtype=torch.bfloat16,
                                           device_map="cuda:0")
    model, processor = wrapper.model, wrapper.processor
    processor.tokenizer.padding_side = "right"
    patch_outer_forward(model)
    model.eval()
    data = RUNS / "model_candidates/qwen3_asr_1_7b/data/smoke_train.jsonl"
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    preprocess = make_preprocess_fn_prefix_only(processor)
    collator = DataCollatorForQwen3ASRFinetuning(processor)
    details = []
    for batch_size in (1, 8):
        for begin in range(0, len(rows), batch_size):
            batch = rows[begin:begin + batch_size]
            inputs = collator([preprocess(row) for row in batch])
            batch_details = []
            for index, row in enumerate(batch):
                supervised = inputs["labels"][index][inputs["labels"][index] != -100]
                decoded = processor.tokenizer.decode(supervised, skip_special_tokens=False)
                expected = row["text"] + processor.tokenizer.eos_token
                if decoded != expected:
                    raise RuntimeError(f"Supervised target differs: {decoded!r} != {expected!r}")
                batch_details.append({"audio":row["audio"], "target":decoded,
                                      "supervised_tokens":len(supervised), "batch_size":batch_size})
            inputs = {k:v.to("cuda").to(torch.bfloat16) if v.is_floating_point()
                      else v.to("cuda") for k,v in inputs.items()}
            with torch.no_grad():
                loss = float(model(**inputs, use_cache=False).loss)
            details.extend({**row, "baseline_loss":loss} for row in batch_details)
    result = {"gpu":torch.cuda.get_device_name(0), "examples":details}
    output = RUNS / "model_candidates/qwen3_asr_1_7b/training_audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    runs_volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def main(action: str = "stage", resume: bool = False, run_name: str = "full_main_v2"):
    """Dispatch Qwen staging, baseline evaluation, training, resume, or smoke actions."""
    if action == "stage":
        stage_model.remote()
    elif action == "smoke":
        evaluate.remote(limit=5)
    elif action == "evaluate":
        evaluate.remote(limit=200)
    elif action == "prepare-training":
        prepare_training_data.remote()
    elif action == "train-smoke":
        train_smoke.remote()
    elif action == "audit-training":
        audit_training.remote()
    elif action == "train-full":
        train_full.remote(resume=resume, run_name=run_name)
    else:
        raise ValueError(f"Unknown action: {action}")
