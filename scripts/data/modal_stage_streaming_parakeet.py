"""Stage NVIDIA's cache-aware streaming Parakeet family checkpoint on Modal."""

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

from pathlib import Path
import hashlib
import json
import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-stage-streaming-parakeet")
volume = modal.Volume.from_name("sapc2-streaming-parakeet-model", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("huggingface-hub==1.28.0"))


@app.function(image=image, cpu=4, memory=8192, timeout=7200,
              volumes={"/stream_model": volume})
def stage():
    """Stage the pinned Nemotron streaming RNNT checkpoint and commit its completion metadata."""
    from huggingface_hub import snapshot_download
    path = Path("/stream_model/nemotron-speech-streaming-en-0.6b")
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="nvidia/nemotron-speech-streaming-en-0.6b",
        local_dir=str(path),
        allow_patterns=("config.json", "generation_config.json",
                        "model.safetensors", "processor_config.json",
                        "tokenizer.json", "tokenizer_config.json"),
        max_workers=4,
    )
    required = ("config.json", "model.safetensors", "processor_config.json",
                "tokenizer.json")
    if any(not (path / name).is_file() for name in required):
        raise RuntimeError("Streaming model is incomplete")
    hashes = {}
    for name in required:
        h = hashlib.sha256()
        with (path / name).open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(block)
        hashes[name] = h.hexdigest()
    result = {"repo_id": "nvidia/nemotron-speech-streaming-en-0.6b",
              "model_file_bytes": (path / "model.safetensors").stat().st_size,
              "sha256": hashes}
    (path / "stage_report.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    """Stage the streaming Parakeet model on Modal and save the local staging report."""
    result = stage.remote()
    out = HERE / "artifacts/streaming_parakeet"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage_report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
