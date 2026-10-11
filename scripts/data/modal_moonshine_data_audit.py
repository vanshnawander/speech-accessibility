"""Audit the exact Train/held-out/Dev files mounted in Moonshine training."""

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
import csv
import json
import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-moonshine-data-audit")
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
source = modal.Volume.from_name("research-release", create_if_missing=False)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=2,
              memory=4096, timeout=600, volumes={"/runs": runs, "/source": source})
def audit():
    """Inspect Modal manifests and label lengths to determine which prepared records Moonshine can train on."""
    import random
    base = Path("/runs/main/finetuning_data")
    splits = {}
    for name in ("train", "validation"):
        with (base / f"{name}.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        splits[name] = {"rows": len(rows), "speakers": {r["speaker"] for r in rows},
                        "ids": {r["id"] for r in rows},
                        "duration_under_12": sum(float(r["duration"]) <= 12 for r in rows),
                        "first": rows[0]}
    with Path("/source/SAPC2-train-dev/manifest/Dev.csv").open(newline="") as stream:
        dev = list(csv.DictReader(stream))
    dev_speakers = {r["speaker"] for r in dev}
    dev_ids = {r["id"] for r in dev}
    with Path("/runs/main/quick_dev_results/dev_200.csv").open(newline="") as stream:
        sample = list(csv.DictReader(stream))
    output = {name: {"rows": part["rows"], "speakers": len(part["speakers"]),
                     "duration_under_12": part["duration_under_12"],
                     "first": part["first"]} for name, part in splits.items()}
    output.update({"train_val_speaker_overlap": len(splits["train"]["speakers"] & splits["validation"]["speakers"]),
                   "train_dev_speaker_overlap": len(splits["train"]["speakers"] & dev_speakers),
                   "heldout_dev_speaker_overlap": len(splits["validation"]["speakers"] & dev_speakers),
                   "train_dev_id_overlap": len(splits["train"]["ids"] & dev_ids),
                   "heldout_dev_id_overlap": len(splits["validation"]["ids"] & dev_ids),
                   "dev_rows": len(dev), "dev_sample_rows": len(sample),
                   "sample_speakers": len({r["speaker"] for r in sample})})
    # Mirror duration bucketing to verify that 10,000 optimizer updates see
    # the complete remote Train split, rather than silently omitting a tail.
    rng = random.Random(42)
    with (base / "train.jsonl").open() as stream:
        ordered = [json.loads(line) for line in stream]
    rng.shuffle(ordered)
    for batch_size in (32, 64, 96):
        batch_sizes = []
        for start in range(0, len(ordered), 256):
            bucket = sorted(ordered[start:start + 256], key=lambda r: float(r["duration"]))
            current = []
            for row in bucket:
                maximum = max([float(r["duration"]) for r in current] + [float(row["duration"])])
                if current and (len(current) >= batch_size or (len(current) + 1) * maximum > 8 * batch_size):
                    batch_sizes.append(len(current))
                    current = []
                current.append(row)
            if current:
                batch_sizes.append(len(current))
        output[f"batch{batch_size}"] = {"microbatches": len(batch_sizes),
                                        "mean_batch_size": sum(batch_sizes) / len(batch_sizes),
                                        "examples_total": sum(batch_sizes)}
    return output


@app.local_entrypoint()
def main():
    """Run the remote data audit and save its report under artifacts/moonshine_streaming."""
    result = audit.remote()
    out = HERE / "artifacts/moonshine_streaming"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
