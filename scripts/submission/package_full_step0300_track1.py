"""Build and verify the self-contained full-fine-tuned Track 1 ZIP."""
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


import hashlib
import json
import os
from pathlib import Path
import zipfile

HERE = _PROJECT_ROOT
SOURCE = HERE / "trained_models/parakeet_ultra/full_step_0300_bf16"
PACKAGE = HERE / "submissions/track1/ultra_full_step0300"
ZIP = HERE / "artifacts/parakeet_ultra_full_step0300_track1.zip"
NAMES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json")


def digest(path: Path) -> str:
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """Verify the evaluated BF16 export, stage its Track 1 wrapper, and build the full-step-300 submission ZIP."""
    report = json.loads((SOURCE / "export_report.json").read_text())
    evaluated = json.loads((HERE / "artifacts/parakeet_full_followup/results.json").read_text())
    if report["export_dtype"] != "bfloat16":
        raise RuntimeError("Export dtype differs from evaluated BF16 inference")
    if report["source_model_sha256"] != evaluated["config"]["source_model_sha256"]:
        raise RuntimeError("Export does not originate from the evaluated full model")
    for name in NAMES:
        path = SOURCE / name
        if not path.is_file() or digest(path) != report["files_sha256"][name]:
            raise RuntimeError(f"Export file hash mismatch: {name}")
    base_model = PACKAGE / "base_model"
    base_model.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        target = base_model / name
        if target.exists():
            if digest(target) != report["files_sha256"][name]:
                raise RuntimeError(f"Existing package file differs: {name}")
        else:
            os.link(SOURCE / name, target)
    files = [PACKAGE / "model.py", PACKAGE / "setup.sh"] + [base_model / name for name in NAMES]
    if not all(path.is_file() for path in files):
        raise RuntimeError("Missing submission file")
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    pending = ZIP.with_suffix(".zip.part")
    with zipfile.ZipFile(pending, "w", allowZip64=True) as archive:
        for path in files:
            compression = zipfile.ZIP_STORED if path.name.endswith(".safetensors") else zipfile.ZIP_DEFLATED
            archive.write(path, path.relative_to(PACKAGE).as_posix(), compress_type=compression)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Corrupt ZIP entry")
        expected = {path.relative_to(PACKAGE).as_posix() for path in files}
        if set(archive.namelist()) != expected:
            raise RuntimeError("Incorrect ZIP root layout")
        for path in files:
            entry = path.relative_to(PACKAGE).as_posix()
            h = hashlib.sha256()
            with archive.open(entry) as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest(path):
                raise RuntimeError(f"Archived bytes differ: {entry}")
    pending.replace(ZIP)
    manifest = {"zip": str(ZIP), "zip_size_bytes": ZIP.stat().st_size,
                "zip_sha256": digest(ZIP), "files": sorted(expected),
                "model_sha256": report["files_sha256"],
                "official_dev_wer": evaluated["wer"], "official_dev_cer": evaluated["cer"],
                "official_dev_records": evaluated["n_utts"],
                "score_scope": "full-model batched Dev evaluation; packaged single-file wrapper needs separate validation"}
    path = HERE / "artifacts/parakeet_ultra_full_step0300_track1_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
