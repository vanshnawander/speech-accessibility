"""Download Modal predictions and score all Dev records with local SCTK."""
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
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = _PROJECT_ROOT
WORK = ROOT / "artifacts/moonshine_streaming/full_dev"
REMOTE = "experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449/full_dev_eval_fast"
VOLUME = "sapc2-training-runs"


def download(step, name, destination):
    """Fetch one step-specific evaluation file from the Modal training volume into its local output directory."""
    remote = f"{REMOTE}/step_{step:06d}/main/{name}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", VOLUME, remote,
                    str(destination)], check=True)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Empty download: {destination}")


def finalize(step):
    """Download completed Dev predictions, run official local SCTK scoring, and save the checkpoint summary."""
    output = WORK / f"step_{step:06d}"
    prediction = output / "predictions.csv"
    quick_result = output / "modal_result.json"
    download(step, "predictions.csv", prediction)
    download(step, "result.json", quick_result)
    report = json.loads(quick_result.read_text())
    if report["metrics"]["records"] != 47929:
        raise RuntimeError("Modal evaluation did not cover all Dev records")
    with prediction.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 47929 or len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("Prediction CSV is incomplete or has duplicate IDs")
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "training_deps"), str(ROOT / "local_eval_deps")])
    environment["PATH"] = str(ROOT / "external/SCTK/bin") + os.pathsep + environment.get("PATH", "")
    manifest = ROOT / "local_parakeet_dev/Dev_full.csv"
    subprocess.run([sys.executable, str(ROOT / "SAPC-template/utils/evaluate.py"),
                    "--split", "Dev-full", "--hyp-csv", str(prediction),
                    "--manifest-csv", str(manifest), "--ref-dir", str(manifest.parent),
                    "--eval-dir", str(output / "sclite"),
                    "--out-json", str(output / "wer_cer.json")],
                   check=True, env=environment)
    official = json.loads((output / "wer_cer.json").read_text())
    if official["n_utts"] != 47929:
        raise RuntimeError("SCTK scored an incomplete Dev set")
    combined = {"step": step, "modal_quick": report["metrics"], "official_sctk": official,
                "prediction_csv": str(prediction)}
    (output / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    return combined


def main():
    """Finalize both selected Moonshine checkpoints and write their full Dev comparison."""
    results = {step: finalize(step) for step in (5500, 6500)}
    (WORK / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
