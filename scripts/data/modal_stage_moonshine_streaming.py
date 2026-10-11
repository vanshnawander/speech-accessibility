"""Stage and checksum the already selected Moonshine Streaming Medium checkpoint."""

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
app = modal.App("sapc2-stage-moonshine-streaming-med")
volume = modal.Volume.from_name("sapc2-moonshine-streaming-med", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface-hub==1.28.0")
NAMES = ("config.json", "generation_config.json", "model.safetensors",
         "preprocessor_config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json")
EXPECTED = {
    "config.json": "a7dced612603dc81ee2604242ccc69cb81131077b92a9a32eef8d6976b5d0efa",
    "generation_config.json": "ff376268d9f8176da72ae0a3ca993778eb972a2f13a4ba0a914dbc3d6c832abe",
    "model.safetensors": "1b431906c919f373c671ffe8516a0125a4e3ffca4a69255c7fd05782abf6a103",
    "preprocessor_config.json": "859e62520a4e44be5bf9559205898ec7adfd2952bdc4f4e62ea724ac6ba460eb",
    "processor_config.json": "a2325cec2c0f66ba9eadf11b0bc77930b25fa1af57e7c9e4fbbcf0cd3e620bf8",
    "tokenizer.json": "28bbc54a47dfa33673affa26010f23ac452685b18c76e81451d9b3ea25a54d54",
    "tokenizer_config.json": "93bb19c92de5c3d03e4a424ba033b2a81a32bdca6dc6f6dba176934dd8a9c6be",
    "special_tokens_map.json": "7755e8a96f77dea5458262fb120decdd6a654be977f3540bc781a0a3443f5974",
}


def digest(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@app.function(image=image, cpu=4, memory=8192, timeout=3600,
              volumes={"/moonshine": volume})
def stage():
    """Download the pinned Moonshine checkpoint into its Modal volume and commit a verified staging report."""
    from huggingface_hub import snapshot_download

    target = Path("/moonshine/moonshine-streaming-med")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id="UsefulSensors/moonshine-streaming-medium",
                      revision="8f3940eb2a1898c38100deb86b90a3636465c498",
                      local_dir=str(target), allow_patterns=list(NAMES))
    actual = {name: digest(target / name) for name in NAMES}
    if actual != EXPECTED:
        raise RuntimeError("Remote Moonshine checkpoint differs from audited local files")
    report = {"repo_id": "UsefulSensors/moonshine-streaming-medium",
              "revision": "8f3940eb2a1898c38100deb86b90a3636465c498",
              "sha256": actual, "model_file_bytes": (target / "model.safetensors").stat().st_size}
    (target / "stage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main():
    """Stage Moonshine on Modal and save the returned checkpoint metadata locally."""
    report = stage.remote()
    out = HERE / "artifacts/moonshine_streaming"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
