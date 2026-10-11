#!/usr/bin/env bash
set -euo pipefail
python3 -m venv /opt/sapc_moonshine_venv
/opt/sapc_moonshine_venv/bin/python -m pip install --upgrade pip
# Moonshine's custom attention masks require torch >= 2.6. Track 2 uses CPU.
/opt/sapc_moonshine_venv/bin/python -m pip install --no-cache-dir \
  'torch==2.9.1' 'torchaudio==2.9.1' 'torchvision==0.24.1' \
  --index-url https://download.pytorch.org/whl/cpu
/opt/sapc_moonshine_venv/bin/python -m pip install --no-cache-dir \
  'transformers==5.16.1' 'tokenizers==0.23.2' \
  'safetensors==0.8.0' 'huggingface-hub==1.28.0' \
  'numpy==2.2.6' 'librosa==0.11.0' 'soundfile==0.13.1' 'scipy==1.17.1'
SUBMISSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Exercise the same base interpreter and import path used by ingestion workers.
python3 - "$SUBMISSION_DIR" <<'SMOKE'
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from model import Model
import torch
import torchaudio
import torchvision
from transformers.masking_utils import create_bidirectional_mask

venv = Path('/opt/sapc_moonshine_venv').resolve()
report = {}
for name, module, version in (('torch', torch, '2.9.1+cpu'),
                              ('torchaudio', torchaudio, '2.9.1+cpu'),
                              ('torchvision', torchvision, '0.24.1+cpu')):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(venv) or module.__version__ != version:
        raise RuntimeError(f'Unexpected {name}: {module.__version__} at {path}')
    report[name] = {'version': module.__version__, 'file': str(path)}
for method in ('reset', 'accept_chunk', 'input_finished', 'set_partial_callback'):
    if not callable(getattr(Model, method, None)):
        raise RuntimeError(f'Missing streaming method: {method}')
print('SAPC_DEPENDENCY_SMOKE=' + json.dumps(report, sort_keys=True))
SMOKE
