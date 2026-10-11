"""Merge the audited step-4600 LoRA and measure a chunk-fed GPU sample."""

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

from pathlib import Path
import json
import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-parakeet-merged-submission")
models = modal.Volume.from_name("speech-parakeet-model", create_if_missing=False)
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
prepared = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
source = modal.Volume.from_name("research-release", create_if_missing=False)
merged = modal.Volume.from_name("sapc2-parakeet-merged-step4600", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.9.1", "transformers==5.16.1",
                         "tokenizers==0.23.2", "safetensors==0.8.0",
                         "peft==0.20.0", "accelerate==1.14.0", "numpy==2.2.6",
                         "librosa==0.11.0", "soundfile==0.13.1",
                         "scipy==1.17.1", "huggingface-hub==1.28.0")
         .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "OMP_NUM_THREADS": "8", "PYTHONPATH": "/app"})
         .add_local_file(HERE / 'scripts/submission/parakeet_merge_worker.py', "/app/parakeet_merge_worker.py")
         .add_local_file(HERE / "submissions/track1/ultra_merged/model.py", "/app/submission_model.py")
         .add_local_file(HERE / "trained_models/parakeet_ultra/lora_l40s_b32_parallel/step_004600/snapshot.json",
                         "/app/parakeet_snapshot.json"))


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=3600,
              volumes={"/models": models, "/runs": runs, "/prepared": prepared,
                       "/source": source, "/merged": merged})
def merge_and_test():
    """Merge the selected LoRA adapter into the base model and verify equivalence on Modal GPU."""
    from parakeet_merge_worker import merge_and_test as worker
    return worker(merged.commit)


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=3600,
              volumes={"/merged": merged, "/prepared": prepared, "/source": source})
def smoke_submission():
    """Load the actual Track 1 Model wrapper on Modal and test sample inference with the exported merged weights."""
    import csv
    import os
    import statistics
    import time
    from submission_model import Model
    from parakeet_merge_worker import DEV, OUT

    os.environ["SAPC_MERGED_MODEL_DIR"] = str(OUT)
    model = Model()
    report = json.loads((OUT / "merge_report.json").read_text())
    expected = {item["id"]: item["merged"] for item in report["equivalence"]}
    with DEV.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    chosen = [row for row in rows if row["id"] in expected]
    if len(chosen) != len(expected):
        raise RuntimeError("Could not find every equivalence WAV")
    timing = []
    for row in chosen:
        path = Path("/prepared") / row["audio_filepath"]
        start = time.monotonic()
        output = model.predict(str(path))
        timing.append(time.monotonic() - start)
        if output != expected[row["id"]]:
            raise RuntimeError(f"Submission wrapper differs on {row['id']}: {output!r}")
    result = {"interface": "Track 1 Model.predict(wav_path)",
              "verified_samples": len(chosen),
              "prediction_matches": len(chosen),
              "median_inference_seconds": statistics.median(timing),
              "mean_inference_seconds": statistics.mean(timing),
              "max_inference_seconds": max(timing),
              "weights": str(OUT / "model.safetensors")}
    return result


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=3600,
              volumes={"/merged": merged, "/prepared": prepared, "/source": source})
def smoke_default_model_path():
    """Exercise Model with no path override, as it runs after ZIP extraction."""
    import csv
    import os
    from parakeet_merge_worker import DEV, OUT

    os.environ.pop("SAPC_MERGED_MODEL_DIR", None)
    default_folder = Path("/app/base_model")
    if default_folder.exists() or default_folder.is_symlink():
        raise RuntimeError("Default model folder is unexpectedly occupied")
    default_folder.symlink_to(OUT, target_is_directory=True)
    from submission_model import Model

    model = Model()
    report = json.loads((OUT / "merge_report.json").read_text())
    expected = {item["id"]: item["merged"] for item in report["equivalence"]}
    with DEV.open(newline="") as stream:
        chosen = [row for row in csv.DictReader(stream) if row["id"] in expected]
    if len(chosen) != 8:
        raise RuntimeError("Expected eight Dev samples")
    for row in chosen:
        actual = model.predict(str(Path("/prepared") / row["audio_filepath"]))
        if actual != expected[row["id"]]:
            raise RuntimeError(f"Default-path prediction mismatch: {row['id']}")
    return {"model_path_mode": "default relative base_model, no environment override",
            "verified_samples": len(chosen), "prediction_matches": len(chosen),
            "model_weights": str(default_folder / "model.safetensors")}


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=3600,
              volumes={"/merged": merged, "/prepared": prepared, "/source": source,
                       "/models": models, "/runs": runs})
def smoke_wide_submission():
    """Compare single-file merged inference with its original adapter on 200 clips."""
    import csv
    import hashlib
    import os
    import torch
    from peft import PeftModel
    from transformers import (ParakeetFeatureExtractor, ParakeetForTDT,
                              ParakeetProcessor, ParakeetTokenizer)
    from parakeet_merge_worker import ADAPTER, BASE, DEV, OUT, predict, read_audio

    os.environ.pop("SAPC_MERGED_MODEL_DIR", None)
    Path("/app/base_model").symlink_to(OUT, target_is_directory=True)
    from submission_model import Model

    with DEV.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    chosen = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:200]
    model = Model()
    base = ParakeetForTDT.from_pretrained(str(BASE), local_files_only=True,
                                          dtype=torch.bfloat16).to("cuda")
    base.generation_config.decoder_start_token_id = base.config.blank_token_id
    adapter = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False).eval()
    processor = ParakeetProcessor(
        feature_extractor=ParakeetFeatureExtractor(feature_size=128),
        tokenizer=ParakeetTokenizer.from_pretrained(str(BASE), local_files_only=True))
    suppress = list(range(base.config.vocab_size,
                          base.config.vocab_size + len(base.config.durations)))
    mismatches = []
    for row in chosen:
        actual = model.predict(str(Path("/prepared") / row["audio_filepath"]))
        reference = predict(adapter, processor, suppress, read_audio(row))
        if actual != reference:
            mismatches.append({"id": row["id"], "single_file_adapter": reference,
                               "single_file_merged": actual})
    return {"sample_selection": "200 smallest SHA-256 IDs from official Dev; no local predictions uploaded",
            "sample_size": len(chosen), "exact_matches": len(chosen) - len(mismatches),
            "mismatches": mismatches}


@app.local_entrypoint()
def main(action: str = "merge"):
    """Dispatch merged-model export or submission smoke testing and save the resulting local report."""
    if action == "merge":
        report = merge_and_test.remote()
        name = "remote_report.json"
    elif action == "smoke":
        report = smoke_submission.remote()
        name = "submission_smoke.json"
    elif action == "smoke_default":
        report = smoke_default_model_path.remote()
        name = "submission_default_path_smoke.json"
    elif action == "smoke_wide":
        report = smoke_wide_submission.remote()
        name = "submission_wide_smoke.json"
    else:
        raise ValueError(action)
    out = HERE / "artifacts/parakeet_merged_step004600"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
