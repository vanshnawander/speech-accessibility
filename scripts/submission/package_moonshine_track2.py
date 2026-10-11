"""Build self-contained Track 2 ZIPs for the selected Moonshine checkpoints."""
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
from pathlib import Path
import shutil
import zipfile

ROOT = _PROJECT_ROOT
SOURCE = ROOT / "submissions/track2/moonshine"
WEIGHTS = ROOT / "trained_models/moonshine_streaming"
OUT = ROOT / "artifacts/moonshine_streaming"
SELECTED = {"best_wer_step005500": "moonshine_streaming_best_wer_step005500_track2.zip",
            "best_cer_step006500": "moonshine_streaming_best_cer_step006500_track2.zip"}
FILES = ("model.safetensors", "config.json", "generation_config.json",
         "preprocessor_config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json")


def sha256(path):
    """Return a file SHA-256 digest using bounded reads."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    """Verify both selected checkpoints, stage the Track 2 interface, and build ZIPs containing only required members."""
    report = json.loads((WEIGHTS / "download_report.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for selection, archive_name in SELECTED.items():
        staged = OUT / f"submission_{selection}"
        staged.mkdir(parents=True, exist_ok=True)
        for name in ("model.py", "setup.sh"):
            shutil.copy2(SOURCE / name, staged / name)
        checkpoint = staged / "checkpoint"
        checkpoint.mkdir(exist_ok=True)
        for name in FILES:
            original = WEIGHTS / selection / name
            expected = report["selected"][selection][name]
            if not original.is_file() or original.stat().st_size != expected["size"]:
                raise RuntimeError(f"Missing or truncated checkpoint member: {original}")
            if sha256(original) != expected["sha256"]:
                raise RuntimeError(f"Checkpoint member hash mismatch: {original}")
            shutil.copy2(original, checkpoint / name)
        archive = OUT / archive_name
        expected_names = {"model.py", "setup.sh"} | {f"checkpoint/{name}" for name in FILES}
        with zipfile.ZipFile(archive, "w", allowZip64=True,
                             compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
            for name in sorted(expected_names):
                bundle.write(staged / name, name)
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist()) != expected_names or bundle.testzip() is not None:
                raise RuntimeError(f"Incomplete or corrupt ZIP: {archive}")
        summary[selection] = {"archive": str(archive), "bytes": archive.stat().st_size,
                              "sha256": sha256(archive),
                              "checkpoint_sha256": report["selected"][selection]["model.safetensors"]["sha256"]}
    (OUT / "submission_packages.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
