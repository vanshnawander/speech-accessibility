"""Score completed Modal segment predictions with the official local SCTK path."""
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
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = _PROJECT_ROOT
REMOTE = "experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449/full_dev_eval_fast"
VOLUME = "sapc2-training-runs"
EXPECTED_SEGMENTS = 51630
EXPECTED_RECORDS = 47929


def score(step):
    """Download complete segment predictions, validate all Dev IDs, assemble text, and run official local SCTK scoring."""
    if step not in (5500, 6500):
        raise ValueError(step)
    output = ROOT / "artifacts/moonshine_streaming/full_dev" / f"step_{step:06d}"
    output.mkdir(parents=True, exist_ok=True)
    segments = output / "segments.jsonl"
    remote = f"{REMOTE}/step_{step:06d}/main/segments.jsonl"
    subprocess.run(["modal", "volume", "get", "--force", VOLUME, remote,
                    str(segments)], check=True)
    parts = {}
    count = 0
    with segments.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            by_index = parts.setdefault(record["id"], {})
            index = int(record["index"])
            if index in by_index:
                raise RuntimeError(f"Duplicate segment: {record['id']}:{index}")
            by_index[index] = record["text"].strip()
            count += 1
    if count != EXPECTED_SEGMENTS or len(parts) != EXPECTED_RECORDS:
        raise RuntimeError(f"Incomplete segments: {count}/{EXPECTED_SEGMENTS}, IDs {len(parts)}")
    manifest = ROOT / "local_parakeet_dev/Dev_full.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_RECORDS or {row["id"] for row in rows} != set(parts):
        raise RuntimeError("Official local Dev manifest differs from Modal predictions")
    predictions = output / "predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "raw_hypos"])
        writer.writeheader()
        for row in rows:
            entries = parts[row["id"]]
            if set(entries) != set(range(len(entries))):
                raise RuntimeError(f"Missing segment for {row['id']}")
            writer.writerow({"id": row["id"],
                             "raw_hypos": " ".join(entries[index] for index in range(len(entries))).strip()})
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "training_deps"), str(ROOT / "local_eval_deps")])
    environment["PATH"] = str(ROOT / "external/SCTK/bin") + os.pathsep + environment.get("PATH", "")
    subprocess.run([sys.executable, str(ROOT / "SAPC-template/utils/evaluate.py"),
                    "--split", "Dev-full", "--hyp-csv", str(predictions),
                    "--manifest-csv", str(manifest), "--ref-dir", str(manifest.parent),
                    "--eval-dir", str(output / "sclite"),
                    "--out-json", str(output / "wer_cer.json")],
                   check=True, env=environment)
    result = json.loads((output / "wer_cer.json").read_text())
    if result["n_utts"] != EXPECTED_RECORDS:
        raise RuntimeError("SCTK did not score every recording")
    summary = {"step": step, "segments": count, "records": len(rows),
               "official_sctk": result, "predictions": str(predictions)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    """Score the selected step 5500 or step 6500 full Dev segment predictions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=(5500, 6500))
    score(parser.parse_args().step)


if __name__ == "__main__":
    main()
