"""Small archive fixtures for the real two-layer SAPC2 preparation path."""

import csv
import io
import json
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.data.modal_training_data import build_manifests, eligible_speakers, extract_split, manifest_speakers


def wav_bytes() -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)
    return stream.getvalue()


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def speaker_tar(speaker: str, *, bad_name: str | None = None) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as inner:
        wav_name = f"{speaker}/{speaker}_one.wav"
        add_bytes(inner, bad_name or wav_name, wav_bytes())
        add_bytes(inner, f"{speaker}/{speaker}.json", json.dumps({
            "Files": [{"Filename": f"{speaker}_one.wav", "Prompt": {"Transcript": "Hello world."}}]
        }).encode())
    return stream.getvalue()


def outer_tar(path: Path, split: str, speakers: list[str], *, bad_name: str | None = None) -> None:
    with tarfile.open(path, mode="w") as outer:
        for speaker in speakers:
            add_bytes(outer, f"{split}/{speaker}.tar", speaker_tar(speaker, bad_name=bad_name))


def write_csv(path: Path, split: str, speakers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "speaker", "audio_filepath", "duration", "text"))
        writer.writeheader()
        for speaker in speakers:
            writer.writerow({"id": f"{speaker}_one", "speaker": speaker,
                             "audio_filepath": f"processed/{split}/{speaker}/{speaker}_one.wav",
                             "duration": "1.0", "text": "Hello world."})


def write_repeated_csv(path: Path, split: str, speakers: list[str], repeats: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "speaker", "audio_filepath", "duration", "text"))
        writer.writeheader()
        for speaker in speakers:
            for index in range(repeats):
                writer.writerow({"id": f"{speaker}_{index}", "speaker": speaker,
                                 "audio_filepath": f"processed/{split}/{speaker}/{speaker}_one.wav",
                                 "duration": "1.0", "text": "Hello world."})


class ModalTrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.prepared = self.root / "prepared"
        self.runs = self.root / "runs"
        (self.source / "processed").mkdir(parents=True)
        outer_tar(self.source / "processed/Train.tar", "Train", ["s1", "s2"])
        outer_tar(self.source / "processed/Dev.tar", "Dev", ["d1"])
        write_csv(self.source / "manifest/Train.csv", "Train", ["s1", "s2"])
        write_csv(self.source / "manifest/Dev.csv", "Dev", ["d1"])

    def test_extract_resume_and_build_smoke_manifests(self):
        speakers = eligible_speakers(self.source / "manifest/Train.csv", max_duration=12, max_chars=120)
        self.assertEqual(speakers, {"s1", "s2"})
        commits = []
        extract_split(self.source / "processed/Train.tar", "Train", self.prepared / "processed",
                      eligible_speakers=speakers, max_speakers=2, on_commit=lambda: commits.append(1))
        extract_split(self.source / "processed/Dev.tar", "Dev", self.prepared / "processed",
                      max_speakers=1, on_commit=lambda: commits.append(1))
        self.assertEqual(len(commits), 3)
        extract_split(self.source / "processed/Train.tar", "Train", self.prepared / "processed",
                      max_speakers=2, on_commit=lambda: commits.append(1))
        self.assertEqual(len(commits), 3)
        summary = build_manifests(self.source, self.prepared, self.runs, smoke=True)
        self.assertEqual((summary["lora_train_rows"], summary["lora_validation_rows"],
                          summary["full_train_rows"], summary["full_dev_rows"]), (1, 1, 2, 1))
        rows = [json.loads(line) for line in (self.runs / "finetuning_data/train.jsonl").read_text().splitlines()]
        self.assertTrue(Path(rows[0]["audio_filepath"]).is_file())
        from scripts.training.modal_train_parakeet import _require_data

        _require_data(self.runs, smoke=True)
        with (self.runs / "finetuning_data/train.jsonl").open("a") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(RuntimeError, "changed since summary"):
            _require_data(self.runs, smoke=True)

    def test_rejects_path_traversal_in_nested_tar(self):
        archive = self.source / "processed/Train.tar"
        outer_tar(archive, "Train", ["s1"], bad_name="s1/../../escape.wav")
        with self.assertRaisesRegex(ValueError, "Unsafe archive"):
            extract_split(archive, "Train", self.prepared / "processed")
        self.assertFalse((self.root / "escape.wav").exists())

    def test_rejects_wrong_manifest_path(self):
        extract_split(self.source / "processed/Train.tar", "Train", self.prepared / "processed")
        extract_split(self.source / "processed/Dev.tar", "Dev", self.prepared / "processed")
        write_csv(self.source / "manifest/Dev.csv", "Train", ["d1"])
        with self.assertRaisesRegex(ValueError, "Unexpected Dev audio_filepath"):
            build_manifests(self.source, self.prepared, self.runs, smoke=True)

    def test_rejects_duplicate_nested_member(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as inner:
            add_bytes(inner, "s1/s1_one.wav", wav_bytes())
            add_bytes(inner, "s1/s1_one.wav", wav_bytes())
            add_bytes(inner, "s1/s1.json", b"{}")
        with tarfile.open(self.source / "processed/Train.tar", mode="w") as outer:
            add_bytes(outer, "Train/s1.tar", stream.getvalue())
        with self.assertRaisesRegex(ValueError, "Duplicate or reserved"):
            extract_split(self.source / "processed/Train.tar", "Train", self.prepared / "processed")

    def test_corrupt_completion_marker_forces_reextraction(self):
        archive = self.source / "processed/Train.tar"
        extract_split(archive, "Train", self.prepared / "processed", max_speakers=1)
        marker = self.prepared / "processed/Train/s1/.sapc_complete.json"
        record = json.loads(marker.read_text())
        record["file_sizes"]["../outside"] = 1
        record["file_count"] += 1
        marker.write_text(json.dumps(record))
        commits = []
        extract_split(archive, "Train", self.prepared / "processed", max_speakers=1,
                      on_commit=lambda: commits.append(1))
        self.assertEqual(commits, [1])
        self.assertNotIn("../outside", json.loads(marker.read_text())["file_sizes"])

    def test_unused_empty_speaker_archive_is_skipped(self):
        archive = self.source / "processed/Train.tar"
        with tarfile.open(archive, mode="w") as outer:
            add_bytes(outer, "Train/unused.tar", speaker_tar("unused", bad_name="unused/unused.json"))
            for speaker in ("s1", "s2"):
                add_bytes(outer, f"Train/{speaker}.tar", speaker_tar(speaker))
        selected = manifest_speakers(self.source / "manifest/Train.csv")
        self.assertEqual(selected, {"s1", "s2"})
        self.assertEqual(extract_split(archive, "Train", self.prepared / "processed",
                                       eligible_speakers=selected), ["s1", "s2"])

    def test_complete_manifest_split_and_dev_sample(self):
        train = [f"s{i:02d}" for i in range(21)]
        dev = [f"d{i:02d}" for i in range(100)]
        sample = wav_bytes()
        for split, speakers in (("Train", train), ("Dev", dev)):
            write_repeated_csv(self.source / f"manifest/{split}.csv", split, speakers,
                               10 if split == "Train" else 2)
            for speaker in speakers:
                directory = self.prepared / "processed" / split / speaker
                directory.mkdir(parents=True)
                (directory / f"{speaker}_one.wav").write_bytes(sample)
        summary = build_manifests(self.source, self.prepared, self.runs)
        self.assertEqual((summary["source_train_speakers"], summary["source_dev_speakers"],
                          summary["lora_train_rows"], summary["lora_validation_rows"],
                          summary["full_train_rows"], summary["full_dev_rows"],
                          summary["dev_sample_rows"]), (21, 100, 10, 200, 210, 200, 200))
        from scripts.training.modal_train_parakeet import _require_data

        _require_data(self.runs, smoke=False)


if __name__ == "__main__":
    unittest.main()
