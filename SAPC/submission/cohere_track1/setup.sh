#!/usr/bin/env bash
# Environment for the Cohere Transcribe Track 1 submission. Same pins as the machine the
# package was verified on (torch 2.9.1 + CUDA 12.8, transformers 5.7.0).
set -euo pipefail
python3 -m venv /opt/sapc_cohere_venv
/opt/sapc_cohere_venv/bin/python -m pip install --no-cache-dir --upgrade pip
/opt/sapc_cohere_venv/bin/python -m pip install --no-cache-dir \
  'torch==2.9.1' 'torchaudio==2.9.1' --index-url https://download.pytorch.org/whl/cu128
/opt/sapc_cohere_venv/bin/python -m pip install --no-cache-dir \
  'transformers==5.7.0' 'tokenizers==0.22.2' 'safetensors==0.7.0' 'accelerate==1.14.0' \
  'numpy==2.2.6' 'librosa==0.11.0' 'soundfile==0.13.1' 'scipy==1.17.1' \
  'sentencepiece==0.2.1' 'protobuf==6.33.5'
