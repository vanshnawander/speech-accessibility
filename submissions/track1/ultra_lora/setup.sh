#!/usr/bin/env bash
set -euo pipefail

python3 -m venv /opt/sapc_ultra_venv
/opt/sapc_ultra_venv/bin/python -m pip install --upgrade pip
# Install the matched CUDA stack together; base-image audio/vision wheels target torch 2.5.
/opt/sapc_ultra_venv/bin/python -m pip install --no-cache-dir \
  "torch==2.9.1" "torchaudio==2.9.1" "torchvision==0.24.1" \
  --index-url https://download.pytorch.org/whl/cu128
/opt/sapc_ultra_venv/bin/python -m pip install --no-cache-dir \
  "transformers==5.16.1" \
  "tokenizers==0.23.2" \
  "safetensors==0.8.0" \
  "peft==0.20.0" \
  "accelerate==1.14.0" \
  "numpy==2.2.6" \
  "librosa==0.11.0" \
  "soundfile==0.13.1" \
  "scipy==1.17.1" \
  "huggingface-hub==1.28.0"
# Use the base interpreter, exactly as ingestion does. A venv-only check misses
# incompatible libraries that can leak in from /opt/conda/site-packages.
SUBMISSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$SUBMISSION_DIR" <<'SMOKE'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from model import Model
import torch
import torchaudio
import torchvision

venv = Path("/opt/sapc_ultra_venv").resolve()
versions = {"torch": "2.9.1", "torchaudio": "2.9.1", "torchvision": "0.24.1"}
report = {}
for name, module in (("torch", torch), ("torchaudio", torchaudio), ("torchvision", torchvision)):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(venv):
        raise RuntimeError(f"{name} leaked from the base environment: {path}")
    if module.__version__.split("+")[0] != versions[name]:
        raise RuntimeError(f"Unexpected {name} version: {module.__version__}")
    report[name] = {"version": module.__version__, "file": str(path)}
assert callable(Model.predict)
print("SAPC_DEPENDENCY_SMOKE=" + json.dumps(report, sort_keys=True))
SMOKE
