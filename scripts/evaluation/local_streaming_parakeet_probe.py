"""Measure genuine cache-aware Nemotron streaming on the local CPU."""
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
import hashlib
import json
import statistics
import time
from pathlib import Path

from streaming_parakeet_probe_worker import audio_from_path, one

HERE = _PROJECT_ROOT
MODEL = HERE / "trained_models/streaming_parakeet/nemotron_base"
ADAPTER = HERE / "trained_models/streaming_parakeet/nemotron_lora_r16_step0300/adapter"
MANIFEST = HERE / "artifacts/streaming_parakeet/Dev_streaming.csv"


def sha256(path: Path) -> str:
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def selected_rows(count: int):
    """Choose the requested number of official streaming Dev IDs and attach their local WAV paths."""
    with MANIFEST.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 123 or not 1 <= count <= len(rows):
        raise ValueError("Expected 123 official streaming Dev rows")
    eligible = rows if count == len(rows) else [r for r in rows if 3 <= float(r["duration"]) <= 12]
    chosen = sorted(eligible, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[:count]
    if len(chosen) != count:
        raise ValueError("Insufficient eligible recordings")
    return chosen


def summarize(samples, paced):
    """Aggregate streaming probe accuracy and defined latency observations for the selected records."""
    value = lambda key: [s[key] for s in samples if s[key] is not None]
    return {"records": len(samples), "empty_outputs": sum(not s["final_text"] for s in samples),
            "median_ttft_from_speech_start_seconds": (
                statistics.median(value("ttft_from_speech_start_seconds")) if paced and value("ttft_from_speech_start_seconds") else None),
            "median_ttft_from_audio_start_seconds": (
                statistics.median(value("ttft_from_audio_start_seconds")) if paced and value("ttft_from_audio_start_seconds") else None),
            "median_ttlt_after_audio_end_seconds": (
                statistics.median(value("ttlt_after_audio_end_seconds")) if paced else None),
            "mean_compute_seconds_per_record": (
                statistics.mean(value("final_visible_from_audio_start_seconds")) if not paced else None)}


def main():
    """Run a local CPU streaming Parakeet probe, optionally loading the downloaded LoRA adapter."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--adapter", action="store_true")
    parser.add_argument("--benchmark-threads", default="",
                        help="Comma-separated CPU thread counts for unpaced throughput comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads not in (1, 2, 4, 6, 8, 12, 16):
        raise ValueError("Choose a supported CPU thread count")
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stage = json.loads((MODEL / "stage_report.json").read_text())
    for name, expected in stage["sha256"].items():
        if sha256(MODEL / name) != expected:
            raise RuntimeError(f"Local base model hash mismatch: {name}")
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    processor.set_num_lookahead_tokens(6)
    model = AutoModelForRNNT.from_pretrained(str(MODEL), local_files_only=True,
                                             dtype=torch.float32).eval()
    if args.adapter:
        from peft import PeftModel
        if sha256(ADAPTER / "adapter_model.safetensors") != "eb5ec5ea2a72051dac3d1e60bfe4bd5923fe4d3d0533d5fed53cdc8a90212dfe":
            raise RuntimeError("Local LoRA adapter hash mismatch")
        model = PeftModel.from_pretrained(model, str(ADAPTER), is_trainable=False).eval()
    if args.benchmark_threads:
        counts = [int(value) for value in args.benchmark_threads.split(",")]
        if args.paced or not counts or any(value not in (1, 2, 4, 6, 8, 12, 16) for value in counts):
            raise ValueError("Throughput benchmark needs supported thread counts and no --paced")
        chosen = selected_rows(args.count)
        audios = [(row, audio_from_path(HERE / "dev" / row["speaker"] /
                                        (row["id"] + "_16kHz.wav"))) for row in chosen]
        results = []
        for threads in counts:
            torch.set_num_threads(threads)
            timings = []
            empties = 0
            for row, audio in audios:
                measured = one(model, processor, audio, paced=False)
                timings.append(measured["final_visible_from_audio_start_seconds"])
                empties += not bool(measured["final_text"])
            entry = {"threads": threads, "records": len(audios),
                     "mean_compute_seconds_per_record": statistics.mean(timings),
                     "median_compute_seconds_per_record": statistics.median(timings),
                     "empty_outputs": empties,
                     "projected_47929_record_seconds_single_worker": 47929 * statistics.mean(timings)}
            results.append(entry)
            print(json.dumps(entry), flush=True)
        report = {"hardware": "Intel Core i7-13620H", "runtime": "local CPU",
                  "adapter": args.adapter, "paced": False,
                  "definition": "Sequential, unpaced cache-aware streaming on identical official Dev subset files. Throughput only; TTFT and TTLT require real-time pacing.",
                  "results": results}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        return
    samples = []
    started = time.monotonic()
    for i, row in enumerate(selected_rows(args.count), 1):
        path = HERE / "dev" / row["speaker"] / (row["id"] + "_16kHz.wav")
        result = one(model, processor, audio_from_path(path), paced=args.paced)
        result.update({"id": row["id"], "reference": row["text"],
                       "mfa_speech_start_seconds": float(row["mfa_speech_start"])})
        first = result["ttft_from_audio_start_seconds"]
        result["ttft_from_speech_start_seconds"] = (
            first - result["mfa_speech_start_seconds"] if first is not None and args.paced else None)
        if not args.paced:
            result["ttft_from_audio_start_seconds"] = None
            result["ttlt_after_audio_end_seconds"] = None
        samples.append(result)
        if i == 1 or i % 10 == 0 or i == args.count:
            print(json.dumps({"completed": i, "total": args.count,
                              "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    report = {"hardware": "Intel Core i7-13620H", "runtime": "local CPU",
              "threads": args.threads, "paced": args.paced, "adapter": args.adapter,
              "transformers": __import__("transformers").__version__,
              "model_sha256": stage["sha256"]["model.safetensors"],
              "summary": summarize(samples, args.paced), "samples": samples}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
