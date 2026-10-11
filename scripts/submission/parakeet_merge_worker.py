"""Audited LoRA merge, prediction equivalence, and real-time chunk input probe."""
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
import queue
import shutil
import threading
import time
import wave
from pathlib import Path

BASE = Path("/models/parakeet-ultra")
ADAPTER = Path("/runs/main/finetuning_runs/lora_l40s_b32_parallel/best_adapter")
OUT = Path("/merged/parakeet_ultra_step004600")
DEV = Path("/source/SAPC2-train-dev/manifest/Dev.csv")


def sha256(path):
    """Return a file SHA-256 digest using bounded reads."""
    hash_ = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def read_audio(row):
    """Read a prepared Dev recording as normalized float32 audio for merge-equivalence checks."""
    import numpy as np
    path = Path("/prepared") / row["audio_filepath"]
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Unexpected WAV format: {row['id']}")
        frames = wav.getnframes()
        samples = np.frombuffer(wav.readframes(frames), dtype="<i2")
    if len(samples) != frames:
        raise ValueError(f"Truncated WAV: {row['id']}")
    return samples.astype(np.float32) / 32768.0


def pick_rows():
    """Select deterministic short Dev recordings for base, adapter, and merged-model comparisons."""
    with DEV.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    # Deterministic, spread across speakers and durations. The IDs stay in the report.
    candidates = [r for r in rows if 4 <= float(r["duration"]) <= 9]
    chosen, speakers = [], set()
    for row in sorted(candidates, key=lambda r: hashlib.sha256(r["id"].encode()).digest()):
        if row["speaker"] in speakers:
            continue
        chosen.append(row)
        speakers.add(row["speaker"])
        if len(chosen) == 8:
            break
    if len(chosen) != 8:
        raise RuntimeError("Could not select eight speakers")
    return chosen


def predict(model, processor, suppress, audio):
    """Run Parakeet generation with the specified suppression settings on one audio array."""
    import torch
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    inputs = inputs.to("cuda").to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = model.generate(**inputs, suppress_tokens=suppress)
    torch.cuda.synchronize()
    return processor.decode(output.sequences[0], skip_special_tokens=True).strip()


def stream_sample(model, processor, suppress, audio):
    """Real-time 100 ms sender, prefix redecoding every 2 s on one decoder thread."""
    chunks = [audio[i:i + 1600] for i in range(0, len(audio), 1600)]
    pending = queue.Queue()
    timing = {}

    def sender():
        """Feed the selected audio at the probe chunk schedule for streaming equivalence measurements."""
        start = time.monotonic()
        timing["start"] = start
        for index, chunk in enumerate(chunks):
            due = start + index * 0.1
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            pending.put(("chunk", chunk, time.monotonic()))
        end = start + len(audio) / 16000
        delay = end - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        timing["audio_end"] = time.monotonic()
        pending.put(("end", None, timing["audio_end"]))

    sender_thread = threading.Thread(target=sender, daemon=True)
    sender_thread.start()
    accumulated, partials = [], []
    previous = ""
    next_decode_samples = 32000
    while True:
        kind, chunk, arrival = pending.get()
        if kind == "end":
            break
        accumulated.append(chunk)
        sample_count = sum(len(part) for part in accumulated)
        if sample_count >= next_decode_samples:
            import numpy as np
            text = predict(model, processor, suppress, np.concatenate(accumulated))
            # Emit only changed, nonempty partials. Prefixes may revise earlier words.
            if text and text != previous:
                partials.append({"audio_seconds_received": sample_count / 16000,
                                 "time_from_start_seconds": time.monotonic() - timing["start"],
                                 "text": text})
                previous = text
            next_decode_samples = (sample_count // 32000 + 1) * 32000
    sender_thread.join()
    import numpy as np
    final = predict(model, processor, suppress, np.concatenate(accumulated))
    finished = time.monotonic()
    if len(np.concatenate(accumulated)) != len(audio):
        raise RuntimeError("Chunk sender lost audio")
    return {"final_text": final, "partials": partials,
            "ttft_from_audio_start_seconds": partials[0]["time_from_start_seconds"] if partials else finished - timing["start"],
            "ttlt_after_audio_end_seconds": finished - timing["audio_end"],
            "total_from_audio_start_seconds": finished - timing["start"],
            "audio_duration_seconds": len(audio) / 16000}


def merge_and_test(commit):
    """Merge LoRA weights, save the complete checkpoint, test decode equivalence, and commit the verified export."""
    import numpy as np
    import torch
    import transformers
    from peft import PeftModel
    from transformers import (ParakeetForTDT, ParakeetFeatureExtractor,
                              ParakeetProcessor, ParakeetTokenizer)

    snapshot = json.loads(Path("/app/parakeet_snapshot.json").read_text())
    for root, hashes in ((BASE, snapshot["base_sha256"]), (ADAPTER, snapshot["adapter_sha256"])):
        for name, expected in hashes.items():
            if sha256(root / name) != expected:
                raise RuntimeError(f"Input hash mismatch: {root / name}")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected an L40S GPU")
    torch.set_num_threads(8)
    model = ParakeetForTDT.from_pretrained(str(BASE), local_files_only=True,
                                           dtype=torch.bfloat16).to("cuda")
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model = PeftModel.from_pretrained(model, str(ADAPTER), is_trainable=False).eval()
    processor = ParakeetProcessor(
        feature_extractor=ParakeetFeatureExtractor(feature_size=128),
        tokenizer=ParakeetTokenizer.from_pretrained(str(BASE), local_files_only=True))
    suppress = list(range(model.config.vocab_size,
                          model.config.vocab_size + len(model.config.durations)))
    rows = pick_rows()
    audios = [read_audio(row) for row in rows]
    original = [predict(model, processor, suppress, audio) for audio in audios]
    print(json.dumps({"event": "adapter_predictions_ready", "count": len(original)}), flush=True)

    merged = model.merge_and_unload(safe_merge=True).eval()
    if any("lora_" in name for name, _ in merged.named_parameters()):
        raise RuntimeError("LoRA parameters remain after merge")
    after = [predict(merged, processor, suppress, audio) for audio in audios]
    comparisons = [{"id": row["id"], "speaker": row["speaker"],
                    "duration": float(row["duration"]), "adapter": a, "merged": b,
                    "equal": a == b}
                   for row, a, b in zip(rows, original, after)]
    if any(not row["equal"] for row in comparisons):
        raise RuntimeError(f"Merged prediction changed: {comparisons}")
    print(json.dumps({"event": "merged_predictions_match", "count": len(after)}), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(OUT), safe_serialization=True)
    shutil.copy2(BASE / "tokenizer.json", OUT / "tokenizer.json")
    if not (OUT / "generation_config.json").is_file():
        merged.generation_config.save_pretrained(str(OUT))
    files = {name: sha256(OUT / name) for name in ("config.json", "model.safetensors",
                                                   "tokenizer.json", "generation_config.json")}
    # Reload serialized weights, so the report validates the exact delivered artifact.
    del model, merged
    torch.cuda.empty_cache()
    reloaded = ParakeetForTDT.from_pretrained(str(OUT), local_files_only=True,
                                              dtype=torch.bfloat16).to("cuda").eval()
    reloaded.generation_config.decoder_start_token_id = reloaded.config.blank_token_id
    reloaded_predictions = [predict(reloaded, processor, suppress, audio) for audio in audios]
    if reloaded_predictions != original:
        raise RuntimeError("Saved and reloaded merged weights changed predictions")

    # A sample experiment, not the competition's CPU-only Track 2 evaluation.
    stream_results = []
    for row, audio, expected in zip(rows[:5], audios[:5], original[:5]):
        observed = stream_sample(reloaded, processor, suppress, audio)
        observed.update({"id": row["id"], "speaker": row["speaker"],
                         "reference": row.get("text", ""),
                         "same_as_offline": observed["final_text"] == expected})
        if not observed["same_as_offline"]:
            raise RuntimeError(f"Streaming final changed: {row['id']}")
        stream_results.append(observed)
        print(json.dumps({"event": "stream_sample", "id": row["id"],
                          "ttft": observed["ttft_from_audio_start_seconds"],
                          "ttlt": observed["ttlt_after_audio_end_seconds"]}), flush=True)
    report = {"checkpoint_step": 4600, "gpu": torch.cuda.get_device_name(),
              "precision": "bfloat16", "transformers": transformers.__version__,
              "input_sha256": snapshot, "merged_file_sha256": files,
              "equivalence": comparisons, "streaming_probe": stream_results,
              "streaming_probe_definition": "100 ms real-time chunks; full-prefix GPU redecoding every 2 s; TTFT measured from audio start, TTLT from audio end; experimental, not Track 2 CPU/MFA latency"}
    (OUT / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    commit()
    return report
