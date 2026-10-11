#!/usr/bin/env python3
"""Reproducible 100-speaker SAPC dev accuracy smoke test using local checkpoints.

Use Python with Transformers >=5.16, CUDA PyTorch, NumPy, and librosa:
  python scripts/evaluation/quick_dev_eval.py prepare
  python scripts/evaluation/quick_dev_eval.py infer --model parakeet
  python scripts/evaluation/quick_dev_eval.py infer --model moonshine
  python scripts/evaluation/quick_dev_eval.py score --model parakeet
  python scripts/evaluation/quick_dev_eval.py score --model moonshine
"""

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
import os
import sys
import time
import wave
from pathlib import Path

ROOT = _PROJECT_ROOT
OUT = Path(os.environ.get("SAPC_DEV_SAMPLE_DIR", ROOT / "quick_dev_results"))
sys.path.insert(0, str(ROOT / "SAPC-template" / "utils"))


def hash_key(value):
    """Return a stable salted hash for deterministic speaker and recording sampling."""
    return hashlib.sha256(f"sapc-quick-dev-v1:{value}".encode()).hexdigest()


def read_audio(path):
    """Validate and convert a 16 kHz mono PCM16 WAV into normalized float32 audio."""
    import numpy as np

    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    return samples.astype("float32") / 32768.0


def prepare():
    """Choose one eligible recording from each of 100 deterministic Dev speakers and write the sample CSV."""
    candidates = []
    for metadata_path in sorted((ROOT / "dev").glob("*.json")):
        data = json.loads(metadata_path.read_text())
        speaker = metadata_path.stem
        files = []
        for item in data.get("Files", []):
            name = Path(str(item.get("Filename", ""))).name
            transcript = (item.get("Prompt") or {}).get("Transcript")
            path = ROOT / "dev" / speaker / name
            if not name.endswith(".wav") or not transcript or not path.is_file():
                continue
            try:
                with wave.open(str(path), "rb") as audio:
                    if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                        continue
                    duration = audio.getnframes() / 16000
            except (OSError, wave.Error):
                continue
            if not 0.5 <= duration <= 30:
                continue
            files.append({"id": Path(name).stem, "speaker": speaker,
                          "audio_filepath": str(path.relative_to(ROOT)),
                          "duration": round(duration, 3),
                          "text": str(transcript).strip().replace("\n", "")})
        if files:
            candidates.append(min(files, key=lambda row: hash_key(row["id"])))
    selected = sorted(candidates, key=lambda row: hash_key(row["speaker"]))[:100]
    if len(selected) != 100:
        raise RuntimeError(f"Only {len(selected)} valid speakers found; expected 100")
    OUT.mkdir(exist_ok=True)
    path = OUT / "dev_100.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(f"Saved {len(selected)} speakers, {sum(x['duration'] for x in selected):.1f}s audio to {path}")


def load_rows():
    """Load the configured quick Dev manifest from SAPC_DEV_SAMPLE_DIR or the default sample folder."""
    with (OUT / os.environ.get("SAPC_DEV_SAMPLE_FILENAME", "dev_100.csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_model(name):
    """Load the local Parakeet or Moonshine base checkpoint on CUDA when available, otherwise CPU."""
    import torch
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if name == "moonshine":
        path = ROOT / "moonshine-streaming-med"
        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        model = MoonshineStreamingForConditionalGeneration.from_pretrained(
            str(path), local_files_only=True, torch_dtype=dtype
        ).to(device).eval()
    else:
        from transformers import ParakeetFeatureExtractor, ParakeetForTDT, ParakeetProcessor, ParakeetTokenizer

        path = ROOT / "parakeet-ultra"
        tokenizer = ParakeetTokenizer.from_pretrained(str(path), local_files_only=True)
        feature_extractor = ParakeetFeatureExtractor(feature_size=128)
        processor = ParakeetProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = ParakeetForTDT.from_pretrained(
            str(path), local_files_only=True, torch_dtype=dtype
        ).to(device).eval()
        model.generation_config.decoder_start_token_id = model.config.blank_token_id
    return model, processor, device, dtype


def infer(name):
    """Decode the selected model on the prepared quick Dev records and write predictions with per-record details."""
    import torch

    rows = load_rows()
    model, processor, device, dtype = load_model(name)
    path = OUT / f"{name}_predictions.csv"
    done = {}
    if path.exists():
        with path.open(newline="") as stream:
            done = {row["id"]: row["raw_hypos"] for row in csv.DictReader(stream)}
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "raw_hypos", "seconds"])
        if not done:
            writer.writeheader()
        for index, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            samples = read_audio(ROOT / row["audio_filepath"])
            inputs = processor(samples, sampling_rate=16000, return_tensors="pt")
            inputs = inputs.to(device)
            inputs = inputs.to(dtype=dtype)
            if name == "moonshine":
                max_length = max(16, min(256, int(len(samples) / 16000 * 6.5) + 8))
            started = time.monotonic()
            with torch.inference_mode():
                if name == "moonshine":
                    generated = model.generate(**inputs, max_length=max_length)
                else:
                    generated = model.generate(
                        **inputs,
                        suppress_tokens=list(range(model.config.vocab_size,
                                                   model.config.vocab_size + len(model.config.durations))),
                    )
            ids = generated.sequences if hasattr(generated, "sequences") else generated
            text = processor.decode(ids[0], skip_special_tokens=True).strip()
            elapsed = time.monotonic() - started
            writer.writerow({"id": row["id"], "raw_hypos": text, "seconds": round(elapsed, 3)})
            stream.flush()
            print(f"{name} {index}/{len(rows)} {elapsed:.1f}s: {text[:90]}", flush=True)


def edit_distance(a, b):
    """Compute unit-cost Levenshtein distance over token or character sequences using two DP rows."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def score_pair(pred, refs, chars=False):
    """Return errors and reference length for the best of the supplied references.

    Inputs must already be normalized. Word scoring splits on whitespace;
    character scoring uses individual characters. Empty references are skipped,
    errors are capped at the reference length, and alternatives tied for the
    best error rate are averaged. This quick
    scorer supports training feedback; final reported scores use official SCTK.
    """
    options = []
    for ref in refs:
        left = list(pred) if chars else pred.split()
        right = list(ref) if chars else ref.split()
        if not right:
            continue
        errors = min(edit_distance(left, right), len(right))
        options.append((errors / len(right), errors, len(right)))
    if not options:
        return 0, 0
    best = min(x[0] for x in options)
    ties = [x for x in options if x[0] == best]
    return sum(x[1] for x in ties) / len(ties), sum(x[2] for x in ties) / len(ties)


def score(name):
    """Normalize predictions and references, then write quick aggregate WER/CER for the selected model."""
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text

    rows = load_rows()
    with (OUT / f"{name}_predictions.csv").open(newline="") as stream:
        predictions = {row["id"]: row["raw_hypos"] for row in csv.DictReader(stream)}
    missing = [row["id"] for row in rows if row["id"] not in predictions]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} predictions; run inference first")
    normalizer = EnglishTextNormalizer()
    totals = {"word_errors": 0.0, "reference_words": 0.0,
              "character_errors": 0.0, "reference_characters": 0.0}
    details = []
    exact_matches = 0
    empty_hypotheses = 0
    for row in rows:
        raw = row["text"]
        refs = [normalizer.norm(raw, apply_markup=True, remove_parentheses=False),
                normalizer.norm(raw, apply_markup=True, remove_parentheses=True)]
        pred = normalize_text(predictions[row["id"]])
        exact_matches += pred in refs
        empty_hypotheses += not predictions[row["id"]].strip()
        we, wn = score_pair(pred, refs)
        ce, cn = score_pair(pred, refs, chars=True)
        totals["word_errors"] += we
        totals["reference_words"] += wn
        totals["character_errors"] += ce
        totals["reference_characters"] += cn
        details.append({**row, "raw_hypos": predictions[row["id"]],
                        "norm_hyp": pred, "norm_ref1": refs[0], "norm_ref2": refs[1],
                        "word_errors": we, "word_count": wn,
                        "char_errors": ce, "char_count": cn})
    with (OUT / f"{name}_details.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    result = {"model": name, "n_utts": len(rows), "n_speakers": len({r['speaker'] for r in rows}),
              "audio_seconds": round(sum(float(r["duration"]) for r in rows), 3),
              "exact_match_rate": exact_matches / len(rows),
              "empty_hypotheses": empty_hypotheses,
              "wer": totals["word_errors"] / totals["reference_words"],
              "cer": totals["character_errors"] / totals["reference_characters"], **totals,
              "method": "Template normalization and min-two-reference clipped edit distance; no sclite UNK alignment"}
    (OUT / f"{name}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    """Dispatch sample preparation, local inference, or quick scoring for the chosen ASR model."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "infer", "score"])
    parser.add_argument("--model", choices=["parakeet", "moonshine"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.model is None:
        parser.error("--model is required for infer/score")
    elif args.action == "infer":
        infer(args.model)
    else:
        score(args.model)


if __name__ == "__main__":
    main()
