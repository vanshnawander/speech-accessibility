#!/usr/bin/env bash
# Environment for the Moonshine Track 2 submissions (CPU only): ONNX Runtime, NumPy and the
# tokenizers library. No PyTorch, transformers or optimum at inference time: model.py runs the
# exported ONNX graphs directly, so the only compiled dependencies are these three wheels.
# model.py adds this environment's site-packages to sys.path, so it works whichever
# interpreter the ingestion program uses, as long as the Python minor version matches
# (the environment is created with the same `python3` that runs the ingestion).
set -euo pipefail
PREFIX="${SAPC_TINY_PREFIX:-/opt/sapc_moonshine_tiny}"
python3 -m venv "$PREFIX"
"$PREFIX/bin/python" -m pip install --no-cache-dir --upgrade pip
"$PREFIX/bin/python" -m pip install --no-cache-dir 'onnxruntime==1.31.0' 'numpy==2.2.6' 'tokenizers==0.22.2'
"$PREFIX/bin/python" -c "import onnxruntime, numpy, tokenizers; print('sapc_moonshine_tiny ready:', onnxruntime.__version__, numpy.__version__, tokenizers.__version__)"
