#!/usr/bin/env bash
set -euo pipefail
# Resolve the repository from this script so callers may launch it from anywhere.
REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$REPOSITORY_ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
exec conda run --no-capture-output -n fi-bench python -u scripts/evaluation/local_parakeet_full_dev.py run "$@"
