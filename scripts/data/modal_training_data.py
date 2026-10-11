"""Prepare SAPC2's nested tar archives and CSVs for the Parakeet trainers."""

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
import os
import shutil
import tarfile
import wave
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Callable


SPLITS = ("Train", "Dev")
MARKER = ".sapc_complete.json"


def _safe_parts(name: str) -> tuple[str, ...]:
    """Return safe relative POSIX path components; reject empty, absolute, and traversal paths."""
    if not name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Unsafe archive or manifest path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts:
        raise ValueError(f"Unsafe archive or manifest path: {name!r}")
    return path.parts


def _speaker_from_outer(name: str, split: str) -> str:
    """Extract a speaker ID from the required split/speaker.tar outer-archive layout."""
    parts = _safe_parts(name)
    if len(parts) != 2 or parts[0] != split or not parts[1].endswith(".tar"):
        raise ValueError(f"Unexpected {split} archive member: {name!r}")
    speaker = parts[1][:-4]
    if not speaker or speaker in (".", ".."):
        raise ValueError(f"Invalid speaker in archive member: {name!r}")
    return speaker


def _existing_complete(directory: Path, outer_size: int) -> bool:
    """Check the extraction marker and recorded file sizes before reusing a speaker directory."""
    marker = directory / MARKER
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text())
        sizes = record.get("file_sizes", {})
        return (
            record.get("outer_size") == outer_size
            and record.get("wav_count", 0) > 0
            and isinstance(sizes, dict)
            and len(sizes) == record.get("file_count")
            and all(isinstance(name, str) and len(_safe_parts(name)) >= 1
                    and name != MARKER and isinstance(size, int) and size >= 0
                    for name, size in sizes.items())
            and all((directory / name).is_file() and (directory / name).stat().st_size == size
                    for name, size in sizes.items())
            and (directory / f"{directory.name}.json").is_file()
        )
    except (OSError, ValueError):
        return False


def _validate_wav(path: Path) -> None:
    """Require a nonempty 16 kHz mono PCM16 WAV before accepting an extracted recording."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        if audio.getnframes() == 0:
            raise ValueError(f"Empty WAV file: {path}")


def _extract_speaker(
    outer: tarfile.TarFile, member: tarfile.TarInfo, split: str, output_root: Path
) -> tuple[str, bool]:
    """Safely extract one speaker archive into staging, then publish it; return its ID and whether it changed."""
    if not member.isfile():
        raise ValueError(f"Expected a regular speaker tar: {member.name}")
    speaker = _speaker_from_outer(member.name, split)
    final = output_root / split / speaker
    if _existing_complete(final, member.size):
        return speaker, False

    stage = output_root / ".staging" / split / speaker
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    wav_count = 0
    file_count = 0
    total_bytes = 0
    file_sizes = {}
    try:
        stream = outer.extractfile(member)
        if stream is None:
            raise ValueError(f"Cannot read speaker tar: {member.name}")
        with tarfile.open(fileobj=stream, mode="r|") as inner:
            for entry in inner:
                parts = _safe_parts(entry.name.rstrip("/") if entry.isdir() else entry.name)
                if parts[0] != speaker:
                    raise ValueError(f"Member escapes speaker {speaker}: {entry.name}")
                if len(parts) == 1:
                    if not entry.isdir():
                        raise ValueError(f"Unexpected speaker root member: {entry.name}")
                    continue
                target = stage.joinpath(*parts[1:])
                if entry.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not entry.isfile():
                    raise ValueError(f"Unsupported tar member: {entry.name}")
                relative = str(PurePosixPath(*parts[1:]))
                if relative == MARKER or relative in file_sizes:
                    raise ValueError(f"Duplicate or reserved tar member: {entry.name}")
                total_bytes += entry.size
                if total_bytes > member.size:
                    raise ValueError(f"Nested tar exceeds its declared size: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = inner.extractfile(entry)
                if source is None:
                    raise ValueError(f"Cannot read nested member: {entry.name}")
                with target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                if target.stat().st_size != entry.size:
                    raise ValueError(f"Size mismatch for extracted member: {entry.name}")
                file_count += 1
                file_sizes[relative] = entry.size
                if target.suffix.lower() == ".wav":
                    _validate_wav(target)
                    wav_count += 1

        metadata = stage / f"{speaker}.json"
        if not metadata.is_file() or not isinstance(json.loads(metadata.read_text()), dict):
            raise ValueError(f"Missing or invalid speaker metadata: {speaker}")
        if wav_count == 0:
            raise ValueError(f"Speaker has no WAV files: {speaker}")
        (stage / MARKER).write_text(json.dumps({
            "archive_member": member.name,
            "outer_size": member.size,
            "file_count": file_count,
            "wav_count": wav_count,
            "payload_bytes": total_bytes,
            "file_sizes": file_sizes,
        }, sort_keys=True) + "\n")
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            shutil.rmtree(final)
        os.replace(stage, final)
        return speaker, True
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def extract_split(
    archive: Path,
    split: str,
    output_root: Path,
    *,
    eligible_speakers: set[str] | None = None,
    max_speakers: int | None = None,
    on_commit: Callable[[], None] | None = None,
) -> list[str]:
    """Extract and validate speakers, committing after every completed speaker."""
    if split not in SPLITS or (max_speakers is not None and max_speakers < 1):
        raise ValueError("Invalid split or max_speakers")
    completed = []
    with tarfile.open(archive, mode="r|") as outer:
        for member in outer:
            speaker = _speaker_from_outer(member.name, split)
            if eligible_speakers is not None and speaker not in eligible_speakers:
                continue
            _, changed = _extract_speaker(outer, member, split, output_root)
            completed.append(speaker)
            if changed and on_commit is not None:
                on_commit()
            print(f"Prepared {split}/{speaker} ({len(completed)} speakers)", flush=True)
            if max_speakers is not None and len(completed) >= max_speakers:
                break
    if max_speakers is not None and len(completed) < max_speakers:
        raise RuntimeError(f"Only {len(completed)}/{max_speakers} eligible {split} speakers found")
    return completed


def _source_path(raw: str, split: str, speaker: str, data_root: Path) -> Path:
    """Resolve the official processed/split/speaker/file.wav path within the prepared data root."""
    parts = _safe_parts(raw)
    if len(parts) != 4 or parts[:3] != ("processed", split, speaker) or not parts[3].endswith(".wav"):
        raise ValueError(f"Unexpected {split} audio_filepath: {raw!r}")
    return data_root.joinpath(*parts)


def _csv_rows(path: Path):
    """Yield official manifest rows after verifying the required CSV columns."""
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "speaker", "audio_filepath", "duration", "text"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}: {required - set(reader.fieldnames or [])}")
        yield from reader


def eligible_speakers(csv_path: Path, *, max_duration: float, max_chars: int | None = None,
                      min_rows: int = 1) -> set[str]:
    """Select speakers with enough usable rows after transcript, duration, and optional character filters."""
    from finetune_parakeet import clean_text

    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    counts = Counter()
    for row in _csv_rows(csv_path):
        text = clean_text(row["text"])
        if (0.5 <= float(row["duration"]) <= max_duration and text
                and (max_chars is None or len(text) <= max_chars)):
            counts[row["speaker"]] += 1
    return {speaker for speaker, count in counts.items() if count >= min_rows}


def manifest_speakers(csv_path: Path) -> set[str]:
    """Return every speaker ID represented in an official split manifest."""
    return {row["speaker"] for row in _csv_rows(csv_path)}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Atomically publish UTF-8 JSONL rows so interrupted writes leave the previous manifest intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".next")
    with temp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def _sha256_file(path: Path) -> str:
    """Hash a file in bounded chunks for manifest identity checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifests(
    source_root: Path, data_root: Path, run_root: Path, *, smoke: bool = False
) -> dict:
    """Create fresh JSONL manifests from the remote CSVs and extracted WAVs."""
    from finetune_parakeet import clean_text
    from quick_dev_eval import hash_key

    run_root.mkdir(parents=True, exist_ok=True)
    summary_path = run_root / "data_summary.json"
    summary_path.unlink(missing_ok=True)

    train_csv = source_root / "manifest/Train.csv"
    dev_csv = source_root / "manifest/Dev.csv"
    if smoke:
        selected_train = {p.name for p in (data_root / "processed/Train").iterdir()
                          if p.is_dir() and (p / MARKER).is_file()}
        selected_dev = {p.name for p in (data_root / "processed/Dev").iterdir()
                        if p.is_dir() and (p / MARKER).is_file()}
        if len(selected_train) < 2 or not selected_dev:
            raise RuntimeError("Smoke preparation needs two Train and one Dev speaker")
        heldout = {min(selected_train, key=hash_key)}
    else:
        selected_train = {row["speaker"] for row in _csv_rows(train_csv)}
        selected_dev = {row["speaker"] for row in _csv_rows(dev_csv)}
        validation_candidates = eligible_speakers(
            train_csv, max_duration=12, max_chars=120, min_rows=10,
        )
        if len(validation_candidates) < 20:
            raise RuntimeError("Fewer than 20 Train speakers have ten short clean validation clips")
        heldout = set(sorted(validation_candidates, key=hash_key)[:20])
        if selected_train & selected_dev:
            raise RuntimeError("Train and Dev speakers overlap")

    full_train = []
    lora_train = []
    validation = defaultdict(list)
    counts = Counter()
    seen_ids = set()
    for row in _csv_rows(train_csv):
        speaker = row["speaker"]
        if speaker not in selected_train:
            continue
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate Train id: {row['id']}")
        seen_ids.add(row["id"])
        text = clean_text(row["text"])
        if not text:
            counts["train_rejected_text"] += 1
            continue
        duration = float(row["duration"])
        if duration <= 0:
            raise ValueError(f"Nonpositive duration: {row['id']}")
        if smoke and (not 0.5 <= duration <= 12 or len(text) > 120):
            continue
        path = _source_path(row["audio_filepath"], "Train", speaker, data_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        record = {"id": row["id"], "speaker": speaker, "audio_filepath": str(path),
                  "duration": duration, "text": text}
        if not smoke or counts[f"full_train_{speaker}"] == 0:
            full_train.append(record)
            counts[f"full_train_{speaker}"] += 1
        if 0.5 <= duration <= 12:
            if speaker in heldout and len(text) <= 120:
                validation[speaker].append(record)
            elif speaker not in heldout and (not smoke or counts[f"lora_train_{speaker}"] == 0):
                lora_train.append(record)
                counts[f"lora_train_{speaker}"] += 1

    heldout_rows = []
    for speaker in sorted(heldout):
        choices = sorted(validation[speaker], key=(
            (lambda row: (len(row["text"]), hash_key(row["id"]))) if smoke
            else (lambda row: hash_key(row["id"]))
        ))
        if not choices:
            raise RuntimeError(f"Held-out Train speaker has no eligible rows: {speaker}")
        heldout_rows.extend(choices[:1 if smoke else 10])
    if not smoke and len(heldout_rows) != 200:
        raise RuntimeError(f"Expected 200 held-out Train recordings, got {len(heldout_rows)}")
    if not lora_train:
        raise RuntimeError("No eligible LoRA training rows")

    full_dev = []
    dev_choices = defaultdict(list)
    seen_dev_ids = set()
    for row in _csv_rows(dev_csv):
        speaker = row["speaker"]
        if speaker not in selected_dev:
            continue
        if row["id"] in seen_dev_ids:
            raise ValueError(f"Duplicate Dev id: {row['id']}")
        seen_dev_ids.add(row["id"])
        duration = float(row["duration"])
        if duration <= 0:
            raise ValueError(f"Nonpositive duration: {row['id']}")
        path = _source_path(row["audio_filepath"], "Dev", speaker, data_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        text = row["text"].strip().replace("\n", " ")
        if not text:
            counts["dev_rejected_text"] += 1
            continue
        record = {"id": row["id"], "speaker": speaker, "audio_filepath": str(path),
                  "duration": duration, "text": text}
        if not smoke or counts[f"full_dev_{speaker}"] == 0:
            full_dev.append(record)
            counts[f"full_dev_{speaker}"] += 1
        if 0.5 <= duration <= 30:
            dev_choices[speaker].append(record)

    primary = [min(rows, key=lambda row: hash_key(row["id"]))
               for rows in dev_choices.values()]
    primary.sort(key=lambda row: hash_key(row["speaker"]))
    if smoke:
        selected_sample = primary[:1]
    else:
        if len(primary) > 200:
            primary = primary[:200]
        primary_ids = {row["id"] for row in primary}
        additional = sorted(
            (row for rows in dev_choices.values() for row in rows
             if row["id"] not in primary_ids),
            key=lambda row: hash_key(row["id"]),
        )
        selected_sample = primary + additional[:200 - len(primary)]
    if not full_train or not full_dev or len(selected_sample) != (1 if smoke else 200):
        raise RuntimeError("Prepared Train/Dev manifests are incomplete")

    _write_jsonl(run_root / "finetuning_data/train.jsonl", lora_train)
    _write_jsonl(run_root / "finetuning_data/validation.jsonl", heldout_rows)
    _write_jsonl(run_root / "full_finetuning_data/train.jsonl", full_train)
    _write_jsonl(run_root / "full_finetuning_data/dev.jsonl", full_dev)
    sample_path = run_root / ("quick_dev_results/dev_1.csv" if smoke
                              else "quick_dev_results/dev_200.csv")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.with_suffix(".next.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "speaker", "audio_filepath", "duration", "text"))
        writer.writeheader()
        writer.writerows(selected_sample)
    os.replace(sample_path.with_suffix(".next.csv"), sample_path)

    output_names = (
        "finetuning_data/train.jsonl",
        "finetuning_data/validation.jsonl",
        "full_finetuning_data/train.jsonl",
        "full_finetuning_data/dev.jsonl",
        "quick_dev_results/dev_1.csv" if smoke else "quick_dev_results/dev_200.csv",
    )
    summary = {
        "smoke": smoke,
        "source_train_speakers": len(selected_train),
        "source_dev_speakers": len(selected_dev),
        "heldout_train_speakers": sorted(heldout),
        "lora_train_rows": len(lora_train),
        "lora_validation_rows": len(heldout_rows),
        "full_train_rows": len(full_train),
        "full_dev_rows": len(full_dev),
        "dev_sample_rows": len(selected_sample),
        "train_csv_sha256": _sha256_file(train_csv),
        "dev_csv_sha256": _sha256_file(dev_csv),
        "outputs_sha256": {name: _sha256_file(run_root / name) for name in output_names},
        "rejected_train_text": counts["train_rejected_text"],
        "rejected_dev_text": counts["dev_rejected_text"],
    }
    temp_summary = summary_path.with_suffix(".next.json")
    temp_summary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temp_summary, summary_path)
    return summary
