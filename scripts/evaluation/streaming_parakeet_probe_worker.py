"""Exercise Transformers' real cache-aware generation on 100 ms paced audio."""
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
import math
import statistics
import threading
import time
import wave
from pathlib import Path

MODEL = Path("/stream_model/nemotron-speech-streaming-en-0.6b")
ADAPTER = Path("/runs/experiments/nemotron_streaming_lora_r16_v3/main/best_adapter")
DEV = Path("/source/SAPC2-train-dev/manifest/Dev.csv")
OFFICIAL = Path("/source/SAPC2-train-dev/manifest/Dev_streaming.csv")
SAMPLE_IDS = (
    "bb82df4d-e1ed-409c-85da-08dbe07efb02_1063_2683",
    "d9892453-ebb1-4d36-7ce0-08dc8ba4f236_29121_6649",
)


def rows(official_sample=0):
    """Load diagnostic or official streaming Dev rows and attach alignment metadata where available."""
    if official_sample:
        if not 1 <= official_sample <= 123:
            raise ValueError("Official sample must have 1-123 records")
        with OFFICIAL.open(newline="") as stream:
            candidates = list(csv.DictReader(stream))
        eligible = (candidates if official_sample == len(candidates) else
                    [row for row in candidates if 3 <= float(row["duration"]) <= 12])
        chosen = sorted(eligible,
                        key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:official_sample]
        if len(chosen) != official_sample:
            raise RuntimeError("Too few official streaming sample records")
        return chosen
    with DEV.open(newline="") as stream:
        lookup = {row["id"]: row for row in csv.DictReader(stream)}
    selected = [lookup.get(uid) for uid in SAMPLE_IDS]
    if any(row is None for row in selected):
        raise RuntimeError("Could not locate selected Dev recordings")
    return selected


def audio_from_path(path):
    """Read a validated 16 kHz mono PCM16 WAV into normalized float32 audio."""
    import numpy as np
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected PCM16 16 kHz mono: {path}")
        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    return audio.astype(np.float32) / 32768.0


def one(model, processor, audio, paced=True):
    """Feed incremental audio into the RNNT streaming decoder and collect partial text and real-time timing events."""
    import numpy as np
    from transformers import TextIteratorStreamer

    sr = 16000
    if len(audio) <= processor.num_samples_first_audio_chunk:
        raise ValueError("Probe requires a recording longer than the first streaming chunk")
    start = time.monotonic()
    audio_end = start + len(audio) / sr
    streamer = TextIteratorStreamer(processor.tokenizer, skip_special_tokens=True,
                                    timeout=120)
    holder = {}

    def wait_for_samples(count):
        # The 100 ms sender exposes samples at real-time intervals. The model
        # only sees the current chunk after that many samples have arrived.
        """Wait until real-time pacing permits the requested number of samples to become visible."""
        if not paced:
            return
        count = min(count, len(audio))
        due = start + math.ceil(count / 1600) * 0.1
        remaining = due - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)

    def feature_chunks():
        """Yield successive feature chunks according to the streaming model input schedule."""
        first_n = processor.num_samples_first_audio_chunk
        wait_for_samples(first_n)
        first = processor(audio[:first_n], sampling_rate=sr, is_streaming=True,
                          is_first_audio_chunk=True, return_tensors="pt")
        yield first.input_features[:, :processor.num_mel_frames_first_audio_chunk, :]
        mel_frame = processor.num_mel_frames_first_audio_chunk
        hop = processor.feature_extractor.hop_length
        n_fft = processor.feature_extractor.n_fft
        samples_per = processor.num_samples_per_audio_chunk
        while True:
            begin = mel_frame * hop - n_fft // 2
            if begin >= len(audio):
                break
            end = begin + samples_per
            wait_for_samples(end)
            segment = audio[begin:min(end, len(audio))]
            if len(segment) < samples_per:
                segment = np.pad(segment, (0, samples_per - len(segment)))
            inputs = processor(segment, sampling_rate=sr, is_streaming=True,
                               is_first_audio_chunk=False, return_tensors="pt")
            features = inputs.input_features
            if features.shape[1] != processor.num_mel_frames_per_audio_chunk:
                raise RuntimeError(f"Wrong streaming mel frame count: {features.shape}")
            yield features
            mel_frame += processor.num_mel_frames_per_audio_chunk
        wait_for_samples(len(audio))

    def generate():
        """Run the incremental RNNT generator and collect failures for the parent probe thread."""
        try:
            import torch
            with torch.inference_mode():
                holder["output"] = model.generate(
                    input_features=feature_chunks(),
                    num_lookahead_tokens=processor.default_num_lookahead_tokens,
                    streamer=streamer, return_dict_in_generate=True)
        except BaseException as exc:
            holder["error"] = repr(exc)
            streamer.end()
        holder["final_time"] = time.monotonic()

    worker = threading.Thread(target=generate, daemon=True)
    worker.start()
    partials = []
    visible = ""
    for fragment in streamer:
        visible += fragment
        if visible.strip() and (not partials or visible.strip() != partials[-1]["text"]):
            partials.append({"time_from_audio_start_seconds": time.monotonic() - start,
                             "text": visible.strip()})
    worker.join()
    if "error" in holder:
        raise RuntimeError(holder["error"])
    final = processor.decode(holder["output"].sequences[0], skip_special_tokens=True).strip()
    return {"final_text": final, "partials": partials,
            "ttft_from_audio_start_seconds": partials[0]["time_from_audio_start_seconds"] if partials else None,
            "ttlt_after_audio_end_seconds": holder["final_time"] - audio_end,
            "audio_duration_seconds": len(audio) / sr,
            "final_visible_from_audio_start_seconds": holder["final_time"] - start}


def probe(use_adapter=False, official_sample=0, paced=True):
    """Load the CPU streaming checkpoint with optional LoRA, evaluate selected records, and return latency and accuracy."""
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    processor.set_num_lookahead_tokens(6)
    model = AutoModelForRNNT.from_pretrained(str(MODEL), local_files_only=True,
                                             dtype=torch.float32).eval()
    if use_adapter:
        from peft import PeftModel
        if not (ADAPTER / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(ADAPTER / "adapter_model.safetensors")
        model = PeftModel.from_pretrained(model, str(ADAPTER), is_trainable=False).eval()
    samples = []
    for row in rows(official_sample):
        path = Path("/prepared") / row["audio_filepath"]
        result = one(model, processor, audio_from_path(path), paced=paced)
        result.update({"id": row["id"], "reference": row["text"]})
        if official_sample:
            result["mfa_speech_start_seconds"] = float(row["mfa_speech_start"])
            first = result["ttft_from_audio_start_seconds"]
            result["ttft_from_speech_start_seconds"] = (
                first - result["mfa_speech_start_seconds"] if first is not None else None)
        samples.append(result)
        print({"id": row["id"], "TTFT": result["ttft_from_audio_start_seconds"],
               "TTLT": result["ttlt_after_audio_end_seconds"]}, flush=True)
    values = [sample["ttft_from_audio_start_seconds"] for sample in samples
              if sample["ttft_from_audio_start_seconds"] is not None]
    speech_values = [sample["ttft_from_speech_start_seconds"] for sample in samples
                     if sample.get("ttft_from_speech_start_seconds") is not None]
    return {"model": "Nemotron ASR Streaming English 0.6B",
            "adapter": use_adapter, "runtime": "CPU, 8 vCPU", "paced": paced,
            "samples": samples,
            "official_streaming_subset_sample_size": official_sample,
            "mean_compute_seconds_per_record": statistics.mean(
                sample["final_visible_from_audio_start_seconds"] for sample in samples) if not paced else None,
            "projected_seconds_for_47929_records_single_worker": (
                47929 * statistics.mean(sample["final_visible_from_audio_start_seconds"]
                                        for sample in samples) if not paced else None),
            "ttft_median_seconds": statistics.median(values) if paced and values else None,
            "ttft_mfa_adjusted_median_seconds": statistics.median(speech_values) if paced and speech_values else None,
            "ttlt_median_seconds": statistics.median(
                sample["ttlt_after_audio_end_seconds"] for sample in samples) if paced else None,
            "definition": (
                "Cache-aware HF streaming generate with 560 ms model chunks. "
                + ("Audio was released at 100 ms real-time intervals; TTFT and TTLT use that paced timeline. "
                   if paced else "Audio was fed without real-time pacing; only compute throughput is meaningful, not TTFT or TTLT. ")
                + "Sample probe, not the full competition Track 2 score.")}
