"""Modal-only GLM-ASR-Nano inference and official dual-reference Dev scoring."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

MODEL_ID = "zai-org/GLM-ASR-Nano-2512"
MODEL_REVISION = "61ba4e0b3309b6656edea3e93e419f7bd5c61957"
MODEL = Path("/model/GLM-ASR-Nano-2512")
SOURCE = Path("/source/SAPC2-train-dev/manifest/Dev.csv")
OUT_ROOT = Path("/runs/evaluations/glm_asr_nano_2512_zero_shot_dev_v1")
SOURCE_SHA256 = "c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96"
EXPECTED_RECORDS = 47929


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".next")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def stage_model(commit):
    from huggingface_hub import snapshot_download
    revision = MODEL_REVISION
    marker = MODEL / "revision.json"
    if (marker.exists() and (MODEL / "model.safetensors").is_file()
            and json.loads(marker.read_text())["revision"] == revision):
        return {"model": MODEL_ID, "revision": revision, "remote_path": str(MODEL), "cached": True}
    MODEL.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, revision=revision, local_dir=str(MODEL),
                      allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])
    if not (MODEL / "model.safetensors").is_file():
        raise RuntimeError("GLM model weights missing after remote download")
    write_json(marker, {"model": MODEL_ID, "revision": revision,
                        "weights_sha256": sha256(MODEL / "model.safetensors")})
    commit()
    return {"model": MODEL_ID, "revision": revision, "remote_path": str(MODEL), "cached": False}


def manifest_rows(limit=0):
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("Official Dev manifest changed")
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_RECORDS or len({r["id"] for r in rows}) != EXPECTED_RECORDS:
        raise RuntimeError("Expected 47,929 unique official Dev recordings")
    if limit:
        if abs(limit) > EXPECTED_RECORDS:
            raise ValueError("Invalid sample size")
        if limit > 0:
            # A stable sample across the manifest, never training or model selection.
            rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[:limit]
        else:
            # Exercise the most demanding full-recording inputs before the long run.
            rows = sorted(rows, key=lambda r: float(r["duration"]), reverse=True)[:abs(limit)]
        rows.sort(key=lambda r: r["id"])
    for row in rows:
        path = Path(row["audio_filepath"])
        if path.parts[:3] != ("processed", "Dev", row["speaker"]) or len(path.parts) != 4:
            raise RuntimeError(f"Invalid Dev audio path: {path}")
        duration = float(row["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Invalid duration for {row['id']}")
        row["audio_filepath"] = str(Path("/prepared") / path)
    return rows


def segments(rows):
    return [{"id": row["id"], "index": 0, "count": 1,
             "duration": float(row["duration"]), "path": row["audio_filepath"]}
            for row in rows]


def read_audio(item):
    import numpy as np
    with wave.open(item["path"], "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise RuntimeError(f"Invalid WAV format: {item['id']}")
        frames = source.getnframes()
        if abs(frames / 16000 - item["duration"]) > .02:
            raise RuntimeError(f"WAV duration differs from manifest: {item['id']}")
        pcm = source.readframes(frames)
    samples = np.frombuffer(pcm, dtype="<i2")
    if len(samples) != frames:
        raise RuntimeError(f"Truncated WAV: {item['id']}")
    return samples.astype(np.float32) / 32768.0


def load_progress(path, allowed):
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    raise RuntimeError("Incomplete prediction log tail")
                item = json.loads(line)
                key = (item["id"], item["index"])
                if key not in allowed or key in done or not isinstance(item["text"], str):
                    raise RuntimeError(f"Invalid duplicate/unknown prediction: {key}")
                done[key] = item
    return done


def decode(commit, limit=0, batch_size=128, padded_audio_seconds=1200):
    import torch
    import transformers
    from transformers import AutoProcessor, GlmAsrForConditionalGeneration
    if batch_size < 1 or batch_size > 256 or padded_audio_seconds < 1:
        raise ValueError("Invalid batch limits")
    rows = manifest_rows(limit)
    items = segments(rows)
    allowed = {(item["id"], item["index"]) for item in items}
    if len(allowed) != len(items):
        raise RuntimeError("Duplicate Dev segments")
    if not (MODEL / "revision.json").is_file():
        raise RuntimeError("Stage the GLM checkpoint on Modal first")
    gpu = torch.cuda.get_device_name()
    if "A10" not in gpu:
        raise RuntimeError(f"Expected A10, got {gpu}")
    out = OUT_ROOT / ("full" if not limit else f"sample_{limit}")
    out.mkdir(parents=True, exist_ok=True)
    revision = json.loads((MODEL / "revision.json").read_text())
    config = {"model": MODEL_ID, "revision": revision, "manifest_sha256": SOURCE_SHA256,
              "records": len(rows), "segments": len(items), "one_shot_per_recording": True,
              "batch_size": batch_size, "max_padded_audio_seconds": padded_audio_seconds,
              "max_new_tokens": 1536, "adaptive_batch_cap": "max(128, ceil(longest_audio_seconds * 12)); retry unfinished clips alone",
              "individual_retry_cap": "max(500, ceil(audio_seconds * 12)), capped at 1536",
              "dtype": "bfloat16",
              "gpu": gpu, "transformers": transformers.__version__, "worker_sha256": sha256(__file__)}
    config_path = out / "config.json"
    done = load_progress(out / "segments.jsonl", allowed)
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        stable = ("model", "revision", "manifest_sha256", "records", "segments",
                  "one_shot_per_recording", "max_new_tokens", "dtype", "transformers")
        if any(previous.get(key) != config[key] for key in stable):
            raise RuntimeError("Saved model/data/decoding configuration differs")
        history = previous.get("batch_history", [{"batch_size": previous["batch_size"],
                  "max_padded_audio_seconds": previous["max_padded_audio_seconds"],
                  "gpu": previous["gpu"], "worker_sha256": previous["worker_sha256"],
                  "completed_at_start": 0}])
        if (history[-1]["batch_size"], history[-1]["max_padded_audio_seconds"],
                history[-1].get("gpu", previous["gpu"]), history[-1]["worker_sha256"]) != (
                batch_size, padded_audio_seconds, gpu, config["worker_sha256"]):
            history.append({"batch_size": batch_size,
                            "max_padded_audio_seconds": padded_audio_seconds,
                            "gpu": gpu,
                            "worker_sha256": config["worker_sha256"],
                            "completed_at_start": len(done)})
        config["batch_history"] = history
    else:
        config["batch_history"] = [{"batch_size": batch_size,
                                    "max_padded_audio_seconds": padded_audio_seconds,
                                    "gpu": gpu,
                                    "worker_sha256": config["worker_sha256"],
                                    "completed_at_start": 0}]
    write_json(config_path, config)
    print(json.dumps({"event": "decode_start", "completed": len(done), **config}), flush=True)
    if len(done) == len(items):
        return {"completed_segments": len(done), "records": len(rows), "remote_path": str(out)}
    torch.set_num_threads(12)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    model = GlmAsrForConditionalGeneration.from_pretrained(
        str(MODEL), local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()

    def predict(audios):
        inputs = processor.apply_transcription_request(audios).to("cuda", dtype=torch.bfloat16)
        cap = min(1536, max(128, math.ceil(max(len(audio) for audio in audios) / 16000 * 12)))
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=cap)
        texts = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        if len(texts) != len(audios):
            raise RuntimeError("Incorrect output batch size")
        eos = model.generation_config.eos_token_id
        eos_ids = {int(eos)} if isinstance(eos, int) else {int(token) for token in eos}
        retried = 0
        if output.shape[1] - inputs.input_ids.shape[1] == cap and cap < 1536:
            suffix = output[:, inputs.input_ids.shape[1]:]
            ended = torch.isin(suffix, torch.tensor(sorted(eos_ids), device=suffix.device)).any(dim=1).tolist()
            for index, has_eos in enumerate(ended):
                if not has_eos:
                    single = processor.apply_transcription_request(audios[index]).to("cuda", dtype=torch.bfloat16)
                    retry_cap = min(1536, max(500, math.ceil(len(audios[index]) / 16000 * 12)))
                    with torch.inference_mode():
                        longer = model.generate(**single, do_sample=False, max_new_tokens=retry_cap)
                    texts[index] = processor.batch_decode(
                        longer[:, single.input_ids.shape[1]:], skip_special_tokens=True)[0]
                    retried += 1
        return [text.strip() for text in texts], retried

    # Confirm the published array-based inference path before the long pass.
    first = next(item for item in items if (item["id"], item["index"]) not in done)
    probe = predict([read_audio(first)])[0][0]
    print(json.dumps({"event": "first_prediction", "id": first["id"], "text": probe}), flush=True)
    pending = [item for item in items if (item["id"], item["index"]) not in done]
    pending.sort(key=lambda item: (item["duration"], item["id"], item["index"]))
    initial, last_commit, started, retries = len(done), len(done), time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=12) as readers, (out / "segments.jsonl").open("a") as stream:
        begin = 0
        while begin < len(pending):
            batch = [pending[begin]]
            while (begin + len(batch) < len(pending) and len(batch) < batch_size
                   and (len(batch) + 1) * pending[begin + len(batch)]["duration"] <= padded_audio_seconds):
                batch.append(pending[begin + len(batch)])
            begin += len(batch)
            audios = list(readers.map(read_audio, batch))
            texts, batch_retries = predict(audios)
            retries += batch_retries
            for item, transcript in zip(batch, texts):
                record = {"id": item["id"], "index": item["index"], "text": transcript}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[(item["id"], item["index"])] = record
            if len(done) - last_commit >= 256 or len(done) == len(items):
                stream.flush()
                os.fsync(stream.fileno())
                elapsed = time.monotonic() - started
                rate = (len(done) - initial) / elapsed
                status = {"state": "decoding", "completed_segments": len(done),
                          "total_segments": len(items), "segments_per_second": rate,
                          "eta_seconds": (len(items) - len(done)) / rate,
                          "individual_retries": retries,
                          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                          "updated_utc": datetime.now(timezone.utc).isoformat()}
                write_json(out / "status.json", status)
                commit()
                last_commit = len(done)
                print(json.dumps(status), flush=True)
    return {"completed_segments": len(done), "records": len(rows), "remote_path": str(out)}


def score(commit, limit=0):
    rows = manifest_rows(limit)
    items = segments(rows)
    out = OUT_ROOT / ("full" if not limit else f"sample_{limit}")
    done = load_progress(out / "segments.jsonl", {(x["id"], x["index"]) for x in items})
    if len(done) != len(items):
        raise RuntimeError(f"Incomplete predictions: {len(done)}/{len(items)} segments")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "raw_hypos"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "raw_hypos": done[(row["id"], 0)]["text"]})
    split = "Dev-full" if not limit else f"Dev-sample-{limit}"
    for number, column in ((1, "norm_text_with_disfluency"), (2, "norm_text_without_disfluency")):
        with (out / f"ref{number}.{split}.norm.trn").open("w", encoding="utf-8") as stream:
            for index, row in enumerate(rows, 1):
                stream.write(f"{row[column]} (utt{index:06d})\n")
    manifest = SOURCE
    if limit:
        manifest = out / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PATH"] = "/opt/SCTK/bin:" + env.get("PATH", "")
    subprocess.run([sys.executable, "/app/SAPC-template/utils/evaluate.py",
                    "--split", split, "--hyp-csv", str(out / "predictions.csv"),
                    "--manifest-csv", str(manifest), "--ref-dir", str(out),
                    "--eval-dir", str(out / "sclite"), "--out-json", str(out / "wer_cer.json")],
                   check=True, env=env)
    metrics = json.loads((out / "wer_cer.json").read_text())
    if metrics["n_utts"] != len(rows) or not all(math.isfinite(metrics[k]) for k in ("wer", "cer")):
        raise RuntimeError("Invalid official Dev score")
    report = {**metrics, "model": MODEL_ID, "records": len(rows),
              "audio_hours": sum(float(r["duration"]) for r in rows) / 3600,
              "scoring": "competition normalization + SCTK + clipped minimum of two references",
              "config": json.loads((out / "config.json").read_text()),
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "results.json", report)
    write_json(out / "status.json", {"state": "complete", "wer": metrics["wer"], "cer": metrics["cer"]})
    commit()
    print(json.dumps(report, indent=2), flush=True)
    return report
