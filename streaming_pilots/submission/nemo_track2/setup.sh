#!/usr/bin/env bash
# CPU environment for the NeMo cache-aware streaming FastConformer (RNN-T, greedy).
# A separate virtual environment (the image's torch 2.5 + CUDA is not used); model.py puts its
# site-packages first on sys.path. Skips the install when the environment is already complete.
set -euo pipefail
PREFIX="${SAPC_NEMO_PREFIX:-/opt/sapc_nemo}"
if [[ -x "$PREFIX/bin/python" ]] && "$PREFIX/bin/python" -c "import nemo.collections.asr, torch, torchvision" 2>/dev/null; then
  echo "sapc_nemo already set up at $PREFIX"; exit 0
fi
python3 -m venv "$PREFIX"
"$PREFIX/bin/python" -m pip install --no-cache-dir -q --upgrade pip
"$PREFIX/bin/python" -m pip install --no-cache-dir -q torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
"$PREFIX/bin/python" -m pip install --no-cache-dir -q 'nemo_toolkit[asr]==3.0.0'
"$PREFIX/bin/python" -c "import torch, nemo; print('sapc_nemo ready: torch', torch.__version__, 'nemo', nemo.__version__)"
