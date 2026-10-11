#!/usr/bin/env python3
"""Download a finished Modal LoRA run and build a self-contained Track 1 ZIP."""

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
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = _PROJECT_ROOT
# Resolve Modal beside the active Python interpreter (fi-bench for local commands).
MODAL = Path(sys.executable).with_name("modal")
VOLUME = "sapc2-training-runs"


def fetch(remote: str, local: Path) -> None:
    """Download one nonempty training artifact from the Modal volume to a local path."""
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(MODAL), "volume", "get", "--force", VOLUME, remote, str(local)],
        check=True,
    )
    if not local.is_file() or local.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty downloaded file: {local}")


def finalize(run_name: str) -> Path:
    """Fetch a completed LoRA run, validate its comparison, and build the self-contained Track 1 ZIP."""
    if not run_name or not all(c.isalnum() or c in "-_" for c in run_name):
        raise ValueError("Run name must contain only letters, digits, hyphens, or underscores")
    remote = f"main/finetuning_runs/{run_name}"
    local = ROOT / "finetuning_runs" / run_name
    # A finished run writes comparison.json only after the best adapter has
    # been reloaded and scored on the fixed Dev sample.
    fetch(f"{remote}/comparison.json", local / "comparison.json")
    comparison = json.loads((local / "comparison.json").read_text())
    if comparison["finetuned"]["n_utts"] < 200:
        raise RuntimeError("Final Dev evaluation used fewer than 200 recordings")

    for name in (
        "config.json", "train_log.jsonl", "baseline_dev_metrics.json",
        "finetuned_dev_metrics.json", "best_adapter/adapter_config.json",
        "best_adapter/adapter_model.safetensors",
    ):
        fetch(f"{remote}/{name}", local / name)

    config = json.loads((local / "config.json").read_text())
    if config["effective_batch_size"] != 32 or config["validation_records"] < 200:
        raise RuntimeError("Downloaded run does not match the expected batch or validation policy")

    from safetensors import safe_open

    with safe_open(local / "best_adapter/adapter_model.safetensors", framework="pt") as tensors:
        if not list(tensors.keys()):
            raise RuntimeError("The downloaded adapter has no tensors")

    base = ROOT / "parakeet-ultra"
    submission = ROOT / "submissions/track1/ultra_lora"
    sources = {
        "model.py": submission / "model.py",
        "setup.sh": submission / "setup.sh",
        "base_model/config.json": base / "config.json",
        "base_model/tokenizer.json": base / "tokenizer.json",
        "base_model/model.safetensors": base / "model.safetensors",
        "adapter/adapter_config.json": local / "best_adapter/adapter_config.json",
        "adapter/adapter_model.safetensors": local / "best_adapter/adapter_model.safetensors",
    }
    for source in sources.values():
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError(f"Missing package input: {source}")
    artifact = ROOT / "artifacts" / f"{run_name}_track1.zip"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=artifact.parent, suffix=".zip", delete=False) as temp:
        pending = Path(temp.name)
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_STORED,
                             allowZip64=True) as archive:
            for name, source in sources.items():
                archive.write(source, arcname=name)
        with zipfile.ZipFile(pending) as archive:
            if archive.testzip() is not None or set(archive.namelist()) != set(sources):
                raise RuntimeError("Track 1 ZIP verification failed")
        os.replace(pending, artifact)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps({"artifact": str(artifact), "adapter": str(local / "best_adapter"),
                      "wer": comparison["finetuned"]["wer"],
                      "baseline_wer": comparison["baseline"]["wer"]}, indent=2))
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="lora_l40s_b32_parallel")
    finalize(parser.parse_args().run_name)
