"""Export the full-weight step-300 Ultra checkpoint in its evaluated BF16 dtype."""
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


from pathlib import Path
import hashlib
import json
import shutil

import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-parakeet-full-bf16-export")
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.9.1", "transformers==5.16.1",
                         "tokenizers==0.23.2", "safetensors==0.8.0",
                         "accelerate==1.14.0", "numpy==2.2.6",
                         "librosa==0.11.0", "soundfile==0.13.1",
                         "scipy==1.17.1", "huggingface-hub==1.28.0")
         .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}))
SOURCE = Path("/runs/experiments/parakeet_ultra_full_from_merged_v2/main/last_model")
TARGET = Path("/runs/experiments/parakeet_ultra_full_from_merged_v2/main/last_model_bf16")


def digest(path: Path) -> str:
    """Return a file SHA-256 digest using bounded reads."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, timeout=1800,
              volumes={"/runs": runs})
def export():
    """Export the selected full-finetuning Parakeet checkpoint in BF16 and commit its file hash report."""
    import torch
    from transformers import ParakeetForTDT

    model = ParakeetForTDT.from_pretrained(str(SOURCE), local_files_only=True,
                                           dtype=torch.bfloat16).to("cuda").eval()
    TARGET.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(TARGET), safe_serialization=True)
    shutil.copy2(SOURCE / "tokenizer.json", TARGET / "tokenizer.json")
    if not (TARGET / "generation_config.json").is_file():
        model.generation_config.save_pretrained(str(TARGET))
    names = ("model.safetensors", "config.json", "tokenizer.json", "generation_config.json")
    files = {name: digest(TARGET / name) for name in names}
    report = {"source_model_sha256": digest(SOURCE / "model.safetensors"),
              "export_dtype": "bfloat16", "files_sha256": files,
              "weight_size_bytes": (TARGET / "model.safetensors").stat().st_size}
    (TARGET / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    runs.commit()
    return report


@app.local_entrypoint()
def main():
    """Run the remote BF16 export and save the returned report locally."""
    report = export.remote()
    out = HERE / "artifacts/parakeet_full_followup"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bf16_export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
