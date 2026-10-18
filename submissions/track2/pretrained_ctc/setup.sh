#!/usr/bin/env bash
set -euo pipefail
python -m pip install torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'nemo_toolkit[asr]==2.7.0' numpy==2.2.6 transformers==4.57.6 protobuf==5.29.5
