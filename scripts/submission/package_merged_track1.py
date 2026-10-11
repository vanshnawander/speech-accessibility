"""Create and integrity-check the self-contained Codabench Track 1 ZIP."""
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
SOURCE = HERE / "trained_models/parakeet_ultra/merged_step_004600"
PACKAGE = HERE / "submissions/track1/ultra_merged"
ARTIFACTS = HERE / "artifacts"
ZIP = ARTIFACTS / "parakeet_ultra_merged_step004600_track1.zip"
WEIGHTS = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json")


def digest(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    """Verify merged step 4600 files against the merge report and build a self-contained Track 1 submission ZIP."""
    manifest = json.loads((SOURCE / "merge_report.json").read_text())
    if manifest["checkpoint_step"] != 4600:
        raise RuntimeError("Unexpected checkpoint")
    if len(manifest["equivalence"]) != 8 or not all(
            comparison["equal"] for comparison in manifest["equivalence"]):
        raise RuntimeError("Merged predictions were not validated")
    for name in WEIGHTS:
        path = SOURCE / name
        if not path.is_file() or digest(path) != manifest["merged_file_sha256"][name]:
            raise RuntimeError(f"Weight hash mismatch: {name}")
    target = PACKAGE / "base_model"
    target.mkdir(parents=True, exist_ok=True)
    for name in WEIGHTS:
        destination = target / name
        if destination.exists():
            if digest(destination) != manifest["merged_file_sha256"][name]:
                raise RuntimeError(f"Existing package file has wrong hash: {name}")
        else:
            os.link(SOURCE / name, destination)
    files = [PACKAGE / "model.py", PACKAGE / "setup.sh"] + [target / name for name in WEIGHTS]
    if not all(path.is_file() for path in files):
        raise RuntimeError("Submission package is incomplete")
    ARTIFACTS.mkdir(exist_ok=True)
    pending = ZIP.with_suffix(".zip.part")
    with zipfile.ZipFile(pending, "w", allowZip64=True) as archive:
        for path in files:
            # Tensor data is already dense binary; avoid costly re-compression.
            compression = zipfile.ZIP_STORED if path.name.endswith(".safetensors") else zipfile.ZIP_DEFLATED
            archive.write(path, path.relative_to(PACKAGE).as_posix(), compress_type=compression)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Submission ZIP has a bad CRC")
        names = set(archive.namelist())
        expected = {path.relative_to(PACKAGE).as_posix() for path in files}
        if names != expected:
            raise RuntimeError(f"ZIP layout mismatch: {names ^ expected}")
        # Validate the uploaded bytes, including the full model, against the files tested above.
        for path in files:
            archived = path.relative_to(PACKAGE).as_posix()
            embedded_hash = hashlib.sha256()
            with archive.open(archived) as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    embedded_hash.update(chunk)
            if embedded_hash.hexdigest() != digest(path):
                raise RuntimeError(f"ZIP payload hash mismatch: {archived}")
    pending.replace(ZIP)
    result = {"zip": str(ZIP), "zip_size_bytes": ZIP.stat().st_size,
              "zip_sha256": digest(ZIP), "files": sorted(expected),
              "merged_model_sha256": manifest["merged_file_sha256"]}
    (ARTIFACTS / "parakeet_ultra_merged_step004600_track1_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
