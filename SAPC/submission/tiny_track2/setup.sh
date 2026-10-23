#!/usr/bin/env bash
# Environment for the Moonshine Tiny Track 2 submission (CPU only). Same pins as the build.
set -euo pipefail
python3 -m venv /opt/sapc_moonshine_tiny
/opt/sapc_moonshine_tiny/bin/python -m pip install --no-cache-dir 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
/opt/sapc_moonshine_tiny/bin/python -m pip install --no-cache-dir \
  'transformers==4.57.6' 'optimum-onnx[onnxruntime]==0.1.0' 'onnxruntime==1.31.0' \
  'numpy==2.2.6' 'sentencepiece==0.2.1'
