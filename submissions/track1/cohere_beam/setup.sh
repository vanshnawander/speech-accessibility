#!/usr/bin/env bash
set -euo pipefail
python3 -m venv /opt/sapc_cohere_venv
/opt/sapc_cohere_venv/bin/python -m pip install --upgrade pip
/opt/sapc_cohere_venv/bin/python -m pip install --no-cache-dir \
  "torch==2.9.1" "torchaudio==2.9.1" "torchvision==0.24.1" \
  --index-url https://download.pytorch.org/whl/cu128
/opt/sapc_cohere_venv/bin/python -m pip install --no-cache-dir \
  "transformers==5.16.1" "tokenizers==0.23.2" "safetensors==0.8.0" \
  "accelerate==1.14.0" "numpy==2.2.6" "librosa==0.11.0" \
  "soundfile==0.13.1" "scipy==1.17.1" "huggingface-hub==1.28.0" \
  "sentencepiece==0.2.1" "protobuf==6.33.5"
SUBMISSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$SUBMISSION_DIR" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from model import Model
import torch, torchaudio, torchvision
root = Path('/opt/sapc_cohere_venv').resolve()
for module, expected in ((torch, '2.9.1'), (torchaudio, '2.9.1'), (torchvision, '0.24.1')):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
    assert module.__version__.split('+')[0] == expected, module.__version__
assert callable(Model.predict)
print('Cohere submission dependency and interface checks passed')
PY
