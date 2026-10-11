"""Download and verify the two selected full-weight Moonshine checkpoints."""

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

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess

VOLUME = "sapc2-training-runs"
PREFIX = "experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449/main"
FILES = ("model.safetensors", "config.json", "generation_config.json",
         "preprocessor_config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json")
ROOT = _PROJECT_ROOT / "trained_models/moonshine_streaming"
SELECTIONS = {"best_wer_step005500": 5500, "best_cer_step006500": 6500}
# Hashes recorded by the full-Dev GPU evaluator for the exact checkpoints it loaded.
EXPECTED_MODEL_SHA256 = {
    "best_wer_step005500": "e89a1faed2d82ca33ea3f3b3072b4689645c7d918911855dcc23d2bfcb2cbec0",
    "best_cer_step006500": "fab8c4983cae2f11a793559ae59d6554973d8b7b094fa033616b5d04d0b8efc3",
}


def digest(path: Path) -> str:
    """Return a file SHA-256 digest using bounded reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def download(name: str, step: int, filename: str):
    """Reuse or download a checkpoint member; require the model weight hash to match the full Dev evaluation."""
    destination = ROOT / name / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    remote = f"{PREFIX}/best_step_{step:06d}/{filename}"
    valid = False
    if destination.is_file() and destination.stat().st_size:
        try:
            if filename == "model.safetensors":
                from safetensors import safe_open
                with safe_open(str(destination), framework="pt", device="cpu") as weights:
                    valid = (destination.stat().st_size > 1_000_000_000
                             and len(weights.keys()) > 300
                             and digest(destination) == EXPECTED_MODEL_SHA256[name])
            else:
                json.loads(destination.read_text())
                valid = True
        except Exception:
            valid = False
    if not valid:
        pending = destination.with_name(destination.name + ".pending")
        pending.unlink(missing_ok=True)
        subprocess.run(["modal", "volume", "get", VOLUME, remote, str(pending)],
                       check=True, capture_output=True, text=True)
        pending.replace(destination)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Empty download: {destination}")
    sha256 = digest(destination)
    if filename == "model.safetensors" and sha256 != EXPECTED_MODEL_SHA256[name]:
        raise RuntimeError(f"Checkpoint differs from full-Dev evaluation: {destination}")
    return name, filename, destination.stat().st_size, sha256


def main():
    """Download both selected checkpoints concurrently, validate their tensor files, and save a hash manifest."""
    jobs = [(name, step, filename) for name, step in SELECTIONS.items() for filename in FILES]
    result = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, *job) for job in jobs]
        for future in as_completed(futures):
            name, filename, size, sha256 = future.result()
            result.setdefault(name, {})[filename] = {"size": size, "sha256": sha256}
            print(json.dumps({"model": name, "file": filename, "bytes": size}), flush=True)
    if any(result[name]["model.safetensors"]["size"] < 1_000_000_000 for name in SELECTIONS):
        raise RuntimeError("Downloaded model weights are unexpectedly small")
    from safetensors import safe_open

    for name in SELECTIONS:
        with safe_open(str(ROOT / name / "model.safetensors"), framework="pt", device="cpu") as weights:
            if len(weights.keys()) < 300:
                raise RuntimeError(f"Incomplete safetensors file for {name}")
    report = ROOT / "download_report.json"
    report.write_text(json.dumps({"remote_prefix": PREFIX, "selected": result}, indent=2) + "\n")
    print(json.dumps({"event": "verified", "report": str(report)}), flush=True)


if __name__ == "__main__":
    main()
