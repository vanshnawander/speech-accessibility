"""Real-time paced local CPU Track 2 probe for selected Moonshine packages."""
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
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import statistics
import sys
import threading
import time
import wave

import numpy as np

ROOT = _PROJECT_ROOT
sys.path.insert(0, str(ROOT / "SAPC-template/utils"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
SELECTIONS = ("best_wer_step005500", "best_cer_step006500")


def rows(path):
    """Read a UTF-8 CSV manifest into dictionaries without changing its row order."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_audio(path):
    """Read a validated 16 kHz mono PCM16 WAV as normalized float32 samples."""
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise RuntimeError(f"Unexpected WAV format: {path}")
        pcm = source.readframes(source.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def percentile(values, fraction):
    """Linearly interpolate a percentile in sorted values; return None for an empty sample."""
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    below, above = math.floor(position), math.ceil(position)
    return ordered[below] if below == above else ordered[below] * (above - position) + ordered[above] * (position - below)


def load_model(selection):
    """Import Model from the staged submission folder and load its packaged CPU checkpoint."""
    target = ROOT / "artifacts/moonshine_streaming" / f"submission_{selection}" / "model.py"
    if not target.is_file():
        raise FileNotFoundError(f"Track 2 package has not been built: {target}")
    specification = importlib.util.spec_from_file_location(f"moonshine_{selection}", target)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.Model()


def probe_one(model, row, local_path):
    """Send 100 ms chunks at real-time pace and measure TTFT from speech start and TTLT after audio end."""
    audio = read_audio(local_path)
    chunks = [audio[i:i + 1600] for i in range(0, len(audio), 1600)]
    mailbox = queue.Queue()
    partials = []
    timings = {}
    failure = []
    model.reset()

    def on_partial(text):
        """Record visible nonempty text and the first callback time relative to the sender start."""
        timestamp = time.monotonic()
        if text.strip():
            partials.append({"seconds_from_send_start": timestamp - timings["send_start"],
                             "text": text})
            timings.setdefault("first_nonempty", timestamp)

    model.set_partial_callback(on_partial)

    def sender():
        """Enqueue audio on monotonic 100 ms deadlines, then signal completion at the oracle audio end."""
        try:
            start = time.monotonic()
            timings["send_start"] = start
            for index, chunk in enumerate(chunks):
                deadline = start + index * 0.1
                wait = deadline - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                mailbox.put(chunk)
            finish = start + len(audio) / 16000
            wait = finish - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            mailbox.put(None)
        except BaseException as exc:
            failure.append(repr(exc))
            mailbox.put(None)

    final = [""]

    def decoder():
        """Consume chunks serially, finalize at EOF, and propagate inference failures to the parent thread."""
        try:
            while True:
                chunk = mailbox.get()
                if chunk is None:
                    final[0] = model.input_finished()
                    timings["final_visible"] = time.monotonic()
                    break
                model.accept_chunk(chunk)
        except BaseException as exc:
            failure.append(repr(exc))

    sender_thread = threading.Thread(target=sender, name="AudioSender")
    decoder_thread = threading.Thread(target=decoder, name="Decoder")
    sender_thread.start()
    decoder_thread.start()
    sender_thread.join()
    decoder_thread.join()
    if failure:
        raise RuntimeError(f"Streaming inference failed for {row['id']}: {failure}")
    start = timings["send_start"]
    first = timings.get("first_nonempty")
    duration = len(audio) / 16000
    return {"id": row["id"], "duration": duration,
            "hypothesis": final[0], "partials": partials,
            "ttft_from_speech_start_seconds": None if first is None else
            first - (start + float(row["mfa_speech_start"])),
            "ttlt_after_audio_end_seconds": timings["final_visible"] - (start + duration),
            "first_text_from_send_start_seconds": None if first is None else first - start,
            "partial_count": len(partials)}


def score(results, source_rows):
    """Aggregate quick dual-reference WER/CER and streaming latency statistics; this is not official SCTK scoring."""
    import quick_dev_eval as quick
    from normalize_hyp import normalize_text

    by_id = {row["id"]: row for row in source_rows}
    totals = [0, 0, 0, 0]
    for record in results:
        row = by_id[record["id"]]
        refs = [row["norm_text_with_disfluency"], row["norm_text_without_disfluency"]]
        hyp = normalize_text(record["hypothesis"])
        we, wn = quick.score_pair(hyp, refs)
        ce, cn = quick.score_pair(hyp, refs, chars=True)
        totals = [a + b for a, b in zip(totals, (we, wn, ce, cn))]
    ttft = [row["ttft_from_speech_start_seconds"] for row in results
            if row["ttft_from_speech_start_seconds"] is not None]
    ttlt = [row["ttlt_after_audio_end_seconds"] for row in results]
    return {"records": len(results), "wer": totals[0] / totals[1],
            "cer": totals[2] / totals[3],
            "empty_outputs": sum(not row["hypothesis"].strip() for row in results),
            "ttft_defined": len(ttft), "median_ttft_seconds": statistics.median(ttft) if ttft else None,
            "p90_ttft_seconds": percentile(ttft, 0.9),
            "median_ttlt_seconds": statistics.median(ttlt),
            "p90_ttlt_seconds": percentile(ttlt, 0.9),
            "timing": "100 ms real-time paced CPU; TTFT from MFA speech start, TTLT after oracle audio end",
            "accuracy": "quick dual-reference normalization, not official sclite"}


def main():
    """Evaluate one or both packaged Moonshine models on the official 123-record CPU streaming subset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", choices=SELECTIONS + ("both",), default="both")
    parser.add_argument("--limit", type=int, default=123)
    args = parser.parse_args()
    streaming = rows(ROOT / "artifacts/streaming_parakeet/Dev_streaming.csv")
    full = {row["id"]: row for row in rows(ROOT / "local_parakeet_dev/Dev_full.csv")}
    if len(streaming) != 123 or not all(row["id"] in full for row in streaming):
        raise RuntimeError("Streaming subset does not match local full Dev")
    streaming = streaming[:args.limit]
    for selection in SELECTIONS if args.selection == "both" else (args.selection,):
        model = load_model(selection)
        results = []
        started = time.monotonic()
        for index, row in enumerate(streaming, 1):
            result = probe_one(model, row, full[row["id"]]["audio_filepath"])
            results.append(result)
            if index % 10 == 0 or index == len(streaming):
                print(json.dumps({"selection": selection, "done": index,
                                  "total": len(streaming),
                                  "elapsed_seconds": time.monotonic() - started}), flush=True)
        output = ROOT / "artifacts/moonshine_streaming" / f"{selection}_cpu_streaming_{len(streaming)}.json"
        report = {"selection": selection, "summary": score(results, streaming),
                  "elapsed_seconds": time.monotonic() - started, "records": results}
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"report": str(output), "summary": report["summary"]}), flush=True)


if __name__ == "__main__":
    main()
