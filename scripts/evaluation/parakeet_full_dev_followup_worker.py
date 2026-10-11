"""Resumable full Dev decode of the full-weight follow-up and official scoring."""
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
from datetime import datetime, timezone
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

import parakeet_full_dev_worker as reference

MODEL = Path("/runs/experiments/parakeet_ultra_full_from_merged_v2/main/last_model")
RUN_RESULT = Path("/runs/experiments/parakeet_ultra_full_from_merged_v2/main/result.json")
OUT = Path("/runs/evaluations/parakeet_ultra_full_followup_last_step0300_full_dev_v1")


def decode_full_dev(commit):
    """Resume full Dev GPU inference for the full-finetuning followup model and commit prediction progress."""
    import numpy as np
    import torch
    import transformers
    from transformers import (ParakeetFeatureExtractor, ParakeetForTDT,
                              ParakeetProcessor, ParakeetTokenizer)

    rows = reference.manifest_rows()
    trial = json.loads(RUN_RESULT.read_text())
    if trial["completed_steps"] != 300 or trial["last_dev"]["records"] != 200:
        raise RuntimeError("Unexpected full-weight trial")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected L40S GPU")
    torch.set_num_threads(12)
    config = {"model": "Parakeet Ultra full-weight step 300 from merged LoRA step 4600",
              "source_model_sha256": reference.digest(MODEL / "model.safetensors"),
              "manifest_sha256": reference.SOURCE_SHA256,
              "records": reference.EXPECTED_RECORDS, "batch_size": 32,
              "padded_audio_seconds": 320, "precision": "bfloat16",
              "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
              "worker_sha256": reference.digest(Path(__file__)),
              "decoding": "greedy TDT, no user token cap, encoder-derived stopping"}
    OUT.mkdir(parents=True, exist_ok=True)
    config_path = OUT / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("Resume configuration changed")
    else:
        reference.write_json(config_path, config)
    done = reference.load_predictions(OUT / "predictions.jsonl", {r["id"] for r in rows})
    print(json.dumps({"event": "ready", "decoded": len(done), **config}), flush=True)
    if len(done) == len(rows):
        return {"decoded": len(done)}
    model = ParakeetForTDT.from_pretrained(str(MODEL), local_files_only=True,
                                           dtype=torch.bfloat16).to("cuda").eval()
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    processor = ParakeetProcessor(
        feature_extractor=ParakeetFeatureExtractor(feature_size=128),
        tokenizer=ParakeetTokenizer.from_pretrained(str(MODEL), local_files_only=True))
    suppress = list(range(model.config.vocab_size,
                          model.config.vocab_size + len(model.config.durations)))

    def read_audio(row):
        """Read and validate one prepared Dev waveform for followup decoding."""
        with wave.open(row["audio_filepath"], "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise RuntimeError(f"Unexpected WAV: {row['id']}")
            frames = stream.getnframes()
            data = np.frombuffer(stream.readframes(frames), dtype="<i2")
        if len(data) != frames or abs(frames / 16000 - float(row["duration"])) > 0.02:
            raise RuntimeError(f"Invalid duration: {row['id']}")
        return data.astype(np.float32) / 32768

    def predict(audios):
        """Generate one followup-model hypothesis and return its decoded text."""
        inputs = processor(audios, sampling_rate=16000, padding=True,
                           return_tensors="pt").to("cuda").to(dtype=torch.bfloat16)
        with torch.inference_mode():
            generated = model.generate(**inputs, suppress_tokens=suppress)
            lengths = model.encoder._get_subsampling_output_length(
                inputs["attention_mask"].sum(-1))
            starts = generated.durations.cumsum(-1) - generated.durations
            valid = starts < lengths[:, None]
        return [processor.decode(ids[mask], skip_special_tokens=True).strip()
                for ids, mask in zip(generated.sequences, valid)]

    pending = [row for row in rows if row["id"] not in done]
    started, initial = time.monotonic(), len(done)
    with ThreadPoolExecutor(max_workers=12) as readers, (OUT / "predictions.jsonl").open("a") as stream:
        for batch in reference.batches(pending, 32):
            batch_started = time.monotonic()
            texts = predict(list(readers.map(read_audio, batch)))
            elapsed = time.monotonic() - batch_started
            if len(texts) != len(batch):
                raise RuntimeError("Prediction count differs from batch")
            for row, output in zip(batch, texts):
                record = {"id": row["id"], "raw_hypos": output,
                          "duration": float(row["duration"]),
                          "batch_records": len(batch), "batch_seconds": elapsed}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                done[row["id"]] = record
            if len(done) % 512 < len(batch) or len(done) == len(rows):
                stream.flush()
                os.fsync(stream.fileno())
                fraction = (len(done) - initial) / max(1, time.monotonic() - started)
                status = {"state": "decoding", "completed": len(done),
                          "total": len(rows), "eta_seconds": int((len(rows) - len(done)) / fraction),
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
                reference.write_json(OUT / "status.json", status)
                commit()
                print(json.dumps(status), flush=True)
    commit()
    return {"decoded": len(done), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}


def score_full_dev(commit):
    """Require every official Dev prediction, run SCTK scoring, and commit the followup metrics."""
    rows = reference.manifest_rows()
    done = reference.load_predictions(OUT / "predictions.jsonl", {r["id"] for r in rows})
    if len(done) != len(rows):
        raise RuntimeError(f"Incomplete Dev predictions: {len(done)}/{len(rows)}")
    with (OUT / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "raw_hypos"])
        writer.writeheader()
        writer.writerows({"id": r["id"], "raw_hypos": done[r["id"]]["raw_hypos"]}
                         for r in rows)
    for index, column in ((1, "norm_text_with_disfluency"),
                          (2, "norm_text_without_disfluency")):
        with (OUT / f"ref{index}.Dev-full.norm.trn").open("w") as stream:
            for order, row in enumerate(rows, 1):
                stream.write(f"{row[column]} (utt{order:06d})\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PATH"] = "/opt/SCTK/bin:" + env.get("PATH", "")
    subprocess.run([sys.executable, "/app/SAPC-template/utils/evaluate.py",
                    "--split", "Dev-full", "--hyp-csv", str(OUT / "predictions.csv"),
                    "--manifest-csv", str(reference.SOURCE), "--ref-dir", str(OUT),
                    "--eval-dir", str(OUT / "sclite"), "--out-json", str(OUT / "wer_cer.json")],
                   check=True, env=env)
    metrics = json.loads((OUT / "wer_cer.json").read_text())
    if metrics["n_utts"] != reference.EXPECTED_RECORDS or not all(
            math.isfinite(metrics[key]) for key in ("wer", "cer")):
        raise RuntimeError("Invalid full Dev score")
    result = {**metrics, "model": "Parakeet Ultra full-weight step 300 from merged LoRA step 4600",
              "speakers": 124,
              "audio_hours": sum(float(r["duration"]) for r in rows) / 3600,
              "scoring": "competition normalization + sclite + SGML/UNK + clipped min-two-reference WER/CER",
              "config": json.loads((OUT / "config.json").read_text()),
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    reference.write_json(OUT / "results.json", result)
    reference.write_json(OUT / "status.json", {"state": "complete", **metrics})
    commit()
    print(json.dumps(result, indent=2), flush=True)
    return result
