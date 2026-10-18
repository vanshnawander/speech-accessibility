#!/usr/bin/env python3
"""Measure incremental CPU processing cost; untrained runs cannot measure ASR latency."""
import argparse
import copy
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from compact_ctc import CompactCTC, Config, TextCodec, load_model
else:
    from scripts.training.compact_ctc import CompactCTC, Config, TextCodec, load_model


def measure(model, audio, repeats=2):
    chunks, final_times, elapsed = [], [], 0.
    codec = TextCodec()
    for repeat in range(repeats + 1):
        stream = model.stream()
        ids = []
        for start in range(0, len(audio), 1600):
            begin = time.perf_counter()
            logits = stream.accept(audio[start:start + 1600])
            ids.extend(logits.argmax(-1).tolist())
            codec.decode(ids)  # Include a representative callback text update.
            duration = time.perf_counter() - begin
            if repeat:
                chunks.append(duration)
                elapsed += duration
        begin = time.perf_counter()
        logits = stream.accept(torch.empty(0), final=True)
        ids.extend(logits.argmax(-1).tolist())
        codec.decode(ids)
        duration = time.perf_counter() - begin
        if repeat:
            final_times.append(duration)
            elapsed += duration
    return {"chunk_ms": {str(p): float(np.percentile(chunks, p) * 1000) for p in (50, 95, 99, 100)},
            "final_flush_ms_p95": float(np.percentile(final_times, 95) * 1000),
            "compute_rtf": elapsed / (repeats * len(audio) / 16000),
            "chunks_measured": len(chunks), "chunk_deadline_misses": sum(t > .1 for t in chunks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 192, 256])
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/compact_ctc/cpu_benchmark.json"))
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1 or min(args.threads) < 1:
        parser.error("seconds, repeats and threads must be positive")
    torch.manual_seed(20261016)
    if args.audio:
        import soundfile as sf
        data, rate = sf.read(args.audio, dtype="float32")
        if rate != 16000 or data.ndim != 1 or not len(data):
            raise ValueError("Expected nonempty 16 kHz mono WAV")
        audio = torch.from_numpy(data)
    else:
        audio = torch.randn(int(16000 * args.seconds)) * .05
    report = {"trained_weights": bool(args.checkpoint), "torch": torch.__version__,
              "platform": platform.platform(), "processor": platform.processor(),
              "audio_seconds": len(audio) / 16000, "results": [],
              "scope": "Unpaced CPU processing cost including features and greedy decode; no TTFT, stability, WER or competition score",
              "frontend": "25 ms window + up to 30 ms frame stacking; zero encoder lookahead"}
    for width in ([0] if args.checkpoint else args.widths):
        model = load_model(args.checkpoint) if args.checkpoint else CompactCTC(Config(width=width, stack=args.stack)).eval()
        params = sum(p.numel() for p in model.parameters())
        variants = [("fp32", model)]
        if args.int8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                quantized = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8)
            variants.append(("dynamic_int8_linear", quantized))
        for precision, candidate in variants:
            for threads in args.threads:
                torch.set_num_threads(threads)
                result = {"config": vars(model.config), "parameters": params, "precision": precision,
                          "threads": threads, **measure(candidate, audio, args.repeats)}
                report["results"].append(result)
                print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
