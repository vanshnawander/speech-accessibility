"""Modal preparation and bounded Parakeet Ultra training entry points."""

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


import argparse
import hashlib
import json
import os
from pathlib import Path

import modal


HERE = _PROJECT_ROOT
SOURCE = Path("/source/SAPC2-train-dev")
PREPARED = Path("/prepared")
RUNS = Path("/runs")
MODEL = Path("/models/parakeet-ultra")

app = modal.App("sapc2-parakeet-training")
source_volume = modal.Volume.from_name("research-release", create_if_missing=False)
prepared_volume = modal.Volume.from_name("sapc2-prepared", create_if_missing=True)
runs_volume = modal.Volume.from_name("sapc2-training-runs", create_if_missing=True)
model_volume = modal.Volume.from_name("speech-parakeet-model", create_if_missing=True)
register_gpu = os.environ.get("SAPC_MODAL_REGISTER_GPU") == "1"
gpu_type = os.environ.get("SAPC_MODAL_GPU_TYPE", "A10")
if gpu_type not in {"A10", "L4", "L40S", "RTX-PRO-6000"}:
    raise ValueError(f"Unsupported SAPC_MODAL_GPU_TYPE: {gpu_type}")

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTHONPATH": "/app"})
    .add_local_file(HERE / 'scripts/data/modal_training_data.py', "/app/modal_training_data.py")
    .add_local_file(HERE / 'scripts/training/finetune_parakeet.py', "/app/finetune_parakeet.py")
    .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1",
        "transformers==5.16.1",
        "tokenizers==0.23.2",
        "safetensors==0.8.0",
        "peft==0.20.0",
        "accelerate==1.14.0",
        "numpy==2.2.6",
        "librosa==0.11.0",
        "soundfile==0.13.1",
        "scipy==1.17.1",
        "huggingface-hub==1.28.0",
    )
    .env({"PYTHONPATH": "/app:/app/SAPC-template/utils",
          "SAPC_MODAL_REGISTER_GPU": "1", "SAPC_MODAL_GPU_TYPE": gpu_type})
    .add_local_file(HERE / 'scripts/training/finetune_parakeet.py', "/app/finetune_parakeet.py")
    .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
    .add_local_dir(HERE / "SAPC-template/utils", "/app/SAPC-template/utils")
)


def _require_model() -> None:
    """Require complete local files for the staged Parakeet base checkpoint."""
    required = {"config.json", "tokenizer.json", "model.safetensors"}
    missing = [name for name in required if not (MODEL / name).is_file()]
    if missing:
        raise RuntimeError(f"Model Volume is missing files: {missing}")
    if (MODEL / "model.safetensors").stat().st_size != 1_255_353_386:
        raise RuntimeError("Parakeet model.safetensors has an unexpected size")


def _require_data(run_root: Path, *, smoke: bool) -> None:
    """Validate prepared manifest counts and hashes against the data summary before any training run."""
    summary_path = run_root / "data_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Missing {summary_path}; prepare data first")
    summary = json.loads(summary_path.read_text())
    if summary.get("smoke") is not smoke:
        raise RuntimeError(f"Wrong prepared data type at {summary_path}")
    expected = summary.get("outputs_sha256")
    required = (
        "finetuning_data/train.jsonl", "finetuning_data/validation.jsonl",
        "full_finetuning_data/train.jsonl", "full_finetuning_data/dev.jsonl",
        "quick_dev_results/dev_1.csv" if smoke else "quick_dev_results/dev_200.csv",
    )
    if not isinstance(expected, dict) or set(expected) != set(required):
        raise RuntimeError(f"Incomplete output hashes in {summary_path}")
    for name in required:
        path = run_root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty prepared manifest: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected[name]:
            raise RuntimeError(f"Prepared output changed since summary creation: {path}")


def _configure_paths(run_root: Path) -> None:
    """Point shared trainer and quick-evaluator defaults at the selected Modal run and model volumes."""
    os.environ["SAPC_TRAIN_ROOT"] = str(run_root)
    os.environ["SAPC_DEV_SAMPLE_DIR"] = str(run_root / "quick_dev_results")
    os.environ["SAPC_DEV_SAMPLE_FILENAME"] = (
        "dev_1.csv" if run_root.name == "smoke" else "dev_200.csv"
    )
    os.environ["PARAKEET_MODEL_DIR"] = str(MODEL)


@app.function(
    image=cpu_image,
    volumes={str(SOURCE.parent): source_volume,
             str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=4,
    memory=8192,
    timeout=1800,
)
def smoke_data() -> dict:
    """Extract a small disjoint speaker subset and build verified smoke manifests on Modal CPU."""
    from modal_training_data import build_manifests, eligible_speakers, extract_split

    root = PREPARED / "smoke"
    train_candidates = eligible_speakers(SOURCE / "manifest/Train.csv", max_duration=12, max_chars=120)
    dev_candidates = eligible_speakers(SOURCE / "manifest/Dev.csv", max_duration=12, max_chars=120)
    train_speakers = extract_split(
        SOURCE / "processed/Train.tar", "Train", root / "processed",
        eligible_speakers=train_candidates, max_speakers=2,
        on_commit=prepared_volume.commit,
    )
    dev_speakers = extract_split(
        SOURCE / "processed/Dev.tar", "Dev", root / "processed",
        eligible_speakers=dev_candidates, max_speakers=1,
        on_commit=prepared_volume.commit,
    )
    summary = build_manifests(SOURCE, root, RUNS / "smoke", smoke=True)
    runs_volume.commit()
    result = {"train_speakers": train_speakers, "dev_speakers": dev_speakers, **summary}
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=cpu_image,
    volumes={str(SOURCE.parent): source_volume,
             str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=8,
    memory=16384,
    timeout=24 * 60 * 60,
)
def prepare_data() -> dict:
    """Resume archive extraction and build complete train, heldout, full Dev, and fixed Dev-sample manifests."""
    from modal_training_data import build_manifests, extract_split, manifest_speakers

    for split in ("Train", "Dev"):
        selected = manifest_speakers(SOURCE / f"manifest/{split}.csv")
        extract_split(
            SOURCE / f"processed/{split}.tar", split, PREPARED / "processed",
            eligible_speakers=selected,
            on_commit=prepared_volume.commit,
        )
    summary = build_manifests(SOURCE, PREPARED, RUNS / "main")
    runs_volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=cpu_image,
    volumes={str(SOURCE.parent): source_volume,
             str(PREPARED): prepared_volume,
             str(RUNS): runs_volume},
    cpu=8,
    memory=16384,
    timeout=3600,
)
def rebuild_manifests() -> dict:
    """Rebuild CSV-derived manifests after audio extraction is already complete."""
    from modal_training_data import build_manifests

    summary = build_manifests(SOURCE, PREPARED, RUNS / "main")
    runs_volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=cpu_image,
    volumes={str(PREPARED): prepared_volume, str(RUNS): runs_volume},
    cpu=8,
    memory=8192,
    timeout=600,
)
def benchmark_io() -> dict:
    """Measure cold small-file reads from the prepared-audio Volume."""
    import time
    import wave
    from concurrent.futures import ThreadPoolExecutor

    _require_data(RUNS / "main", smoke=False)
    with (RUNS / "main/finetuning_data/train.jsonl").open() as stream:
        paths = [json.loads(next(stream))["audio_filepath"] for _ in range(96)]

    def read(path: str) -> int:
        """Load the saved run data needed to construct the remote result report."""
        with wave.open(path, "rb") as audio:
            return len(audio.readframes(audio.getnframes()))

    started = time.monotonic()
    serial = [read(path) for path in paths[:32]]
    serial_seconds = time.monotonic() - started
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool:
        parallel = list(pool.map(read, paths[32:64]))
    parallel_seconds = time.monotonic() - started
    started = time.monotonic()
    serial_again = [read(path) for path in paths[64:96]]
    serial_again_seconds = time.monotonic() - started
    result = {"serial_32_seconds": round(serial_seconds, 3),
              "parallel_32_seconds": round(parallel_seconds, 3),
              "serial_again_32_seconds": round(serial_again_seconds, 3),
              "bytes": [sum(serial), sum(parallel), sum(serial_again)]}
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=cpu_image,
    volumes={str(SOURCE.parent): source_volume,
             str(MODEL.parent): model_volume,
             str(RUNS): runs_volume},
    cpu=2,
    memory=2048,
    timeout=300,
)
def check_setup() -> dict:
    """Check staged model files and source archive sizes without starting training."""
    _require_model()
    source_files = [SOURCE / "processed/Train.tar", SOURCE / "processed/Dev.tar",
                    SOURCE / "manifest/Train.csv", SOURCE / "manifest/Dev.csv"]
    for path in source_files:
        if not path.is_file():
            raise RuntimeError(f"Missing source data: {path}")
    status = {"model_bytes": (MODEL / "model.safetensors").stat().st_size,
              "source_files": [str(path) for path in source_files],
              "smoke_prepared": (RUNS / "smoke/data_summary.json").is_file(),
              "main_prepared": (RUNS / "main/data_summary.json").is_file()}
    if status["smoke_prepared"]:
        _require_data(RUNS / "smoke", smoke=True)
    if status["main_prepared"]:
        _require_data(RUNS / "main", smoke=False)
    print(json.dumps(status, indent=2), flush=True)
    return status


@app.function(
    image=gpu_image,
    volumes={str(MODEL.parent): model_volume},
    cpu=4,
    memory=8192,
    timeout=900,
)
def check_model() -> dict:
    """Load the exact staged checkpoint in the training image without a GPU."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import ParakeetForTDT, ParakeetTokenizer

    _require_model()
    base = ParakeetForTDT.from_pretrained(
        str(MODEL), local_files_only=True, dtype=torch.bfloat16
    )
    tokenizer = ParakeetTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none"
    ))
    trainable = sum(parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad)
    if trainable != 786_432 or not tokenizer("Hello world.")["input_ids"]:
        raise RuntimeError(f"Unexpected LoRA/tokenizer setup: {trainable} parameters")
    result = {"model_class": type(base).__name__, "torch": torch.__version__,
              "trainable_parameters": trainable}
    print(json.dumps(result, indent=2), flush=True)
    return result


def _lora_args(*, smoke: bool, steps: int, resume: bool, run_name: str) -> argparse.Namespace:
    """Build validated smoke or production LoRA trainer arguments for a simple run name."""
    if steps < 1 or not run_name or "/" in run_name or run_name in (".", ".."):
        raise ValueError("Specify positive steps and a simple run name")
    return argparse.Namespace(
        action="train", run_dir=f"finetuning_runs/{run_name}",
        max_duration=12.0, max_tokens=80, steps=steps,
        accumulation=1 if smoke else 2,
        microbatch=1 if smoke else 16,
        lr=1e-4,
        warmup_steps=1 if smoke else 50,
        schedule_steps=2 if smoke else 9000,
        min_lr_ratio=0.1,
        early_stop_patience=0 if smoke else 5,
        early_stop_min_delta=0.001,
        eval_every=1 if smoke else 100,
        dev_every=0 if smoke else 250,
        seed=42, resume=resume, limit=0,
        training_forward=False, smoke=smoke,
        max_run_seconds=0 if smoke else 20 * 60 * 60,
    )


def _run_lora(*, smoke: bool, steps: int, resume: bool, run_name: str) -> dict:
    """Configure shared trainer paths, verify inputs, and execute LoRA with volume commit callbacks."""
    import torch

    run_root = RUNS / ("smoke" if smoke else "main")
    _require_model()
    _require_data(run_root, smoke=smoke)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Parakeet training requires a CUDA GPU with bfloat16 support")
    print(json.dumps({"event":"gpu_ready", "gpu":torch.cuda.get_device_name(0),
                      "gpu_total_gb":torch.cuda.get_device_properties(0).total_memory / 1e9,
                      "requested_gpu":gpu_type, "resume":resume}), flush=True)
    _configure_paths(run_root)
    import finetune_parakeet as trainer

    args = _lora_args(smoke=smoke, steps=steps, resume=resume, run_name=run_name)
    trainer.train(args, checkpoint_callback=runs_volume.commit)
    runs_volume.commit()
    checkpoint = run_root / args.run_dir / "resume.pt"
    if not checkpoint.is_file():
        raise RuntimeError(f"Training returned without a resumable checkpoint: {checkpoint}")
    result = {"checkpoint": str(checkpoint), "bytes": checkpoint.stat().st_size,
              "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(result, indent=2), flush=True)
    return result


if register_gpu:
    @app.function(
        image=gpu_image,
        gpu=gpu_type,
        volumes={str(PREPARED): prepared_volume,
                 str(MODEL.parent): model_volume,
                 str(RUNS): runs_volume},
        cpu=8,
        memory=32768,
        timeout=3600,
    )
    def benchmark_batch(batch_size: int = 4, longest: bool = False) -> dict:
        """Measure representative GPU batch memory and throughput without launching a production training run."""
        import time

        import torch

        if not 2 <= batch_size <= 32:
            raise ValueError("Benchmark batch size must be between 2 and 32")
        run_root = RUNS / "main"
        _require_model()
        _require_data(run_root, smoke=False)
        _configure_paths(run_root)
        import finetune_parakeet as trainer

        model, processor = trainer.load_model()
        model.eval()
        rows = []
        with (run_root / "finetuning_data/train.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if not (11.5 <= row["duration"] <= 12 if longest
                        else 3 <= row["duration"] <= 10):
                    continue
                tokens = processor.tokenizer(row["text"], add_special_tokens=False)["input_ids"]
                if 0 < len(tokens) <= 80:
                    candidate = {**row, "tokens": tokens}
                    if not longest:
                        rows.append(candidate)
                    elif len(rows) < batch_size:
                        rows.append(candidate)
                    else:
                        shortest = min(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
                        if len(tokens) > len(rows[shortest]["tokens"]):
                            rows[shortest] = candidate
                if not longest and len(rows) == batch_size:
                    break
        if len(rows) != batch_size:
            raise RuntimeError("Not enough representative rows to benchmark")

        with torch.no_grad():
            batched = float(trainer.batch_loss_for(model, processor, rows))
            separate = sum(float(trainer.loss_for(model, processor, row))
                           for row in rows) / batch_size
        if abs(batched - separate) > max(0.03, 0.02 * abs(separate)):
            raise RuntimeError(f"Batched TDT loss differs from individual mean: {batched} vs {separate}")
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        loss = trainer.batch_loss_for(model, processor, rows)
        loss.backward()
        torch.cuda.synchronize()
        result = {"gpu": torch.cuda.get_device_name(0), "batch_size": batch_size,
                  "batched_loss": batched, "individual_mean_loss": separate,
                  "forward_backward_seconds": round(time.monotonic() - started, 3),
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                  "max_audio_seconds": max(row["duration"] for row in rows),
                  "max_tokens": max(len(row["tokens"]) for row in rows),
                  "longest": longest}
        if batch_size == 32 and not longest:
            del loss
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.monotonic()
            for half in (rows[:16], rows[16:]):
                (trainer.batch_loss_for(model, processor, half) / 2).backward()
            torch.cuda.synchronize()
            result["two_by_16_seconds"] = round(time.monotonic() - started, 3)
            result["two_by_16_peak_gpu_gb"] = round(
                torch.cuda.max_memory_allocated() / 1e9, 3
            )
        print(json.dumps(result, indent=2), flush=True)
        return result


    @app.function(
        image=gpu_image,
        gpu=gpu_type,
        volumes={str(PREPARED): prepared_volume,
                 str(MODEL.parent): model_volume,
                 str(RUNS): runs_volume},
        cpu=8,
        memory=32768,
        timeout=3600,
    )
    def smoke_lora(steps: int = 1, resume: bool = False) -> dict:
        """Run the bounded LoRA smoke configuration and return its training report."""
        if steps > 2:
            raise ValueError("GPU smoke is limited to two optimizer updates")
        run_name = f"lora_smoke_{gpu_type.lower().replace('-', '_')}"
        return _run_lora(smoke=True, steps=steps, resume=resume, run_name=run_name)


    @app.function(
        image=gpu_image,
        gpu=gpu_type,
        volumes={str(PREPARED): prepared_volume,
                 str(MODEL.parent): model_volume,
                 str(RUNS): runs_volume},
        cpu=8,
        memory=32768,
        timeout=24 * 60 * 60,
    )
    def train_lora(steps: int, resume: bool = False, run_name: str = "lora_main") -> dict:
        """Train or resume the production LoRA configuration and commit checkpoints to the training volume."""
        return _run_lora(smoke=False, steps=steps, resume=resume, run_name=run_name)


@app.local_entrypoint()
def main(action: str = "check", steps: int = 1, resume: bool = False,
         run_name: str = "lora_main", batch_size: int = 4, longest: bool = False):
    """Dispatch staging checks, data preparation, batch benchmarks, or Parakeet LoRA/full-training actions."""
    if action == "check":
        check_setup.remote()
    elif action == "check-model":
        check_model.remote()
    elif action == "smoke-data":
        smoke_data.remote()
    elif action == "prepare":
        prepare_data.remote()
    elif action == "rebuild-manifests":
        rebuild_manifests.remote()
    elif action == "benchmark-io":
        benchmark_io.remote()
    elif action == "smoke-lora":
        if not register_gpu:
            raise RuntimeError("Set SAPC_MODAL_REGISTER_GPU=1 to register GPU functions")
        smoke_lora.remote(steps=steps, resume=resume)
    elif action == "benchmark-batch":
        if not register_gpu:
            raise RuntimeError("Set SAPC_MODAL_REGISTER_GPU=1 to register GPU functions")
        benchmark_batch.remote(batch_size=batch_size, longest=longest)
    elif action == "train-lora":
        if not register_gpu:
            raise RuntimeError("Set SAPC_MODAL_REGISTER_GPU=1 to register GPU functions")
        train_lora.remote(steps=steps, resume=resume, run_name=run_name)
    else:
        raise ValueError(f"Unknown action: {action}")
