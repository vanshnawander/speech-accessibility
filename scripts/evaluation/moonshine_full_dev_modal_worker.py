"""Resumable full Dev decoding of selected Moonshine checkpoints on Modal L40S.

Every recording is decoded completely in consecutive segments of at most 20 s.
This matches the packaged CPU wrapper's final transcription boundaries.
"""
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


from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import wave

import numpy as np

ROOT = Path("/runs/experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449")
SOURCE = ROOT / "main"
MANIFEST = Path("/source/SAPC2-train-dev/manifest/Dev.csv")
PREPARED = Path("/prepared")
STEPS = {5500, 6500}


def sha256(path: Path) -> str:
    """Return a file SHA-256 digest using bounded reads."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest():
    """Load and validate all 47,929 unique official Dev records in their original order."""
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 47929 or len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError(f"Unexpected full Dev manifest: {len(rows)}")
    return rows


def path_for(row):
    """Resolve an official audio path against the prepared volume unless it is already absolute."""
    relative = Path(row["audio_filepath"])
    return relative if relative.is_absolute() else PREPARED / relative


def make_items(rows):
    """Plan consecutive 20-second segments without opening every WAV at startup.

    Args:
        rows: Official Dev records with ID, audio_filepath, and duration fields.

    Returns:
        A list of segment descriptors and their per-record segment counts. WAV
        validation occurs during segment reads; the final segment reads to EOF
        so rounding in manifest durations cannot truncate the recording.
    """
    items = []
    by_id = {}
    for row in rows:
        path = path_for(row)
        duration = float(row["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Invalid manifest duration: {row['id']}")
        # The official duration is rounded to 0.01 s. The last segment reads
        # through the WAV's actual EOF so that no audio samples are omitted.
        count = max(1, math.ceil((duration - 0.05) / 20))
        for index in range(count):
            begin = index * 20 * 16000
            items.append({"id": row["id"], "index": index, "count": count,
                          "path": str(path), "begin": begin,
                          "duration": max(0.01, min(20.05, duration - index * 20))})
        by_id[row["id"]] = count
    return items, by_id


def read_segment(item):
    """Read one validated WAV segment; the final segment includes all samples through the actual file EOF."""
    with wave.open(item["path"], "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise RuntimeError(f"Unexpected WAV format: {item['path']}")
        frames = source.getnframes()
        if item["begin"] >= frames:
            raise RuntimeError(f"Segment begins after audio end: {item['id']}:{item['index']}")
        end = frames if item["index"] == item["count"] - 1 else item["begin"] + 20 * 16000
        if end > frames:
            raise RuntimeError(f"Manifest duration exceeds audio: {item['id']}:{item['index']}")
        source.setpos(item["begin"])
        pcm = source.readframes(end - item["begin"])
    result = np.frombuffer(pcm, dtype="<i2")
    if len(result) != end - item["begin"]:
        raise RuntimeError(f"Truncated segment: {item['id']}:{item['index']}")
    return result.astype(np.float32) / 32768.0


def load_progress(path: Path):
    """Read saved segment text keyed by recording ID and segment index, rejecting duplicate results."""
    complete = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (record["id"], int(record["index"]))
                if key in complete:
                    raise RuntimeError(f"Duplicate persisted segment: {key}")
                complete[key] = record
    return complete


def batches(items, max_items=32, max_padded_seconds=320):
    """Group segments by duration within item-count and padded-audio limits for GPU decoding."""
    current = []
    for item in sorted(items, key=lambda item: item["duration"]):
        padded = (len(current) + 1) * item["duration"]
        if current and (len(current) >= max_items or padded > max_padded_seconds):
            yield current
            current = []
        current.append(item)
    if current:
        yield current


def score_predictions(rows, by_id, complete):
    """Join recording segments and aggregate quick normalized dual-reference WER/CER."""
    import quick_dev_eval as quick
    from normalize_hyp import normalize_text

    totals = [0, 0, 0, 0]
    empty = 0
    joined = []
    for row in rows:
        text = " ".join(complete[(row["id"], index)]["text"].strip()
                        for index in range(by_id[row["id"]])).strip()
        joined.append({"id": row["id"], "raw_hypos": text})
        empty += not bool(text)
        refs = [row["norm_text_with_disfluency"], row["norm_text_without_disfluency"]]
        hypothesis = normalize_text(text)
        we, wn = quick.score_pair(hypothesis, refs)
        ce, cn = quick.score_pair(hypothesis, refs, chars=True)
        totals = [a + b for a, b in zip(totals, (we, wn, ce, cn))]
    return joined, {"records": len(rows), "wer": totals[0] / totals[1],
                    "cer": totals[2] / totals[3], "empty_outputs": empty,
                    "word_errors": totals[0], "reference_words": totals[1],
                    "character_errors": totals[2], "reference_characters": totals[3],
                    "scoring": "quick dual-reference aggregate; not official sclite"}


def evaluate(step, commit, smoke=False):
    """Resume L40S segment decoding for one checkpoint, commit progress, and return complete quick-score metadata."""
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    if step not in STEPS:
        raise ValueError(f"Unselected step: {step}")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected L40S")
    torch.set_num_threads(12)
    checkpoint = SOURCE / f"best_step_{step:06d}"
    output = ROOT / "full_dev_eval_fast" / f"step_{step:06d}" / ("smoke" if smoke else "main")
    output.mkdir(parents=True, exist_ok=True)
    manifest_hash = sha256(MANIFEST)
    config = {"step": step, "checkpoint": str(checkpoint),
              "model_sha256": sha256(checkpoint / "model.safetensors"),
              "manifest_sha256": manifest_hash, "precision": "FP32 weights/BF16 autocast",
              "batch_size_max": 32, "max_padded_seconds": 320,
              "long_clip_policy": "20 s segments from rounded manifest duration; final segment reads actual WAV EOF",
              "decoder_cap": "max_new_tokens=max(24,min(256,ceil(segment_seconds*10)+16))"}
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Evaluation configuration changed during resume")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    if (output / "result.json").is_file():
        return json.loads((output / "result.json").read_text())

    rows = read_manifest()
    if smoke:
        rows = rows[:32]
    items, by_id = make_items(rows)
    expected_keys = {(item["id"], item["index"]) for item in items}
    progress = output / "segments.jsonl"
    complete = load_progress(progress)
    if not set(complete).issubset(expected_keys):
        raise RuntimeError("Existing segment progress does not match manifest")
    pending = [item for item in items if (item["id"], item["index"]) not in complete]
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        str(checkpoint), local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa").to("cuda").eval()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as pool, progress.open("a", encoding="utf-8") as stream:
        for group_number, group in enumerate(batches(pending), 1):
            audios = list(pool.map(read_segment, group))
            inputs = processor(audios, sampling_rate=16000,
                               padding=True, return_tensors="pt").to("cuda")
            limit = max(24, min(256, math.ceil(max(item["duration"] for item in group) * 10) + 16))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(**inputs, max_new_tokens=limit)
            texts = processor.batch_decode(generated, skip_special_tokens=True)
            if len(texts) != len(group):
                raise RuntimeError("Generation batch output count changed")
            for item, text in zip(group, texts):
                record = {"id": item["id"], "index": item["index"],
                          "text": text.strip(), "duration": item["duration"]}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                complete[(item["id"], item["index"])] = record
            stream.flush()
            if group_number % 20 == 0 or len(complete) == len(items):
                status = {"step": step, "segments_done": len(complete),
                          "segments_total": len(items), "records_total": len(rows),
                          "elapsed_seconds": time.monotonic() - start,
                          "eta_seconds": (len(items) - len(complete)) *
                          (time.monotonic() - start) /
                          max(1, len(complete) - (len(items) - len(pending))),
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
                (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
                commit()
                print(json.dumps({"event": "progress", **status}), flush=True)
    if len(complete) != len(items):
        raise RuntimeError(f"Incomplete Dev decoding: {len(complete)}/{len(items)}")
    predictions, score = score_predictions(rows, by_id, complete)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "raw_hypos"])
        writer.writeheader()
        writer.writerows(predictions)
    result = {"checkpoint_step": step, "config": config, "metrics": score,
              "segments": len(items), "long_recordings": sum(count > 1 for count in by_id.values()),
              "decode_seconds": time.monotonic() - start,
              "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    commit()
    print(json.dumps({"event": "completed", "result": result}), flush=True)
    return result
