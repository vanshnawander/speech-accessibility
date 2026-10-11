#!/usr/bin/env bash
# Validate Track 1 dependency installation and Model import using the competition
# image's base interpreter. This check does not initialize a model or use a GPU.
set -euo pipefail

variant="${1:-ultra_merged}"
case "$variant" in
  ultra_merged|ultra_lora|ultra_full_step0300) ;;
  *) echo "Usage: $0 [ultra_merged|ultra_lora|ultra_full_step0300]" >&2; exit 2 ;;
esac

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
package="$root/submissions/track1/$variant"
report_dir="$root/artifacts/parakeet_ingestion_fix"
image="xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406"
mkdir -p "$report_dir"

# Use a fresh disposable container so locally installed dependencies cannot make
# the check pass. setup.sh finishes by importing Model through base python3.
docker run --rm --entrypoint /bin/bash \
  --mount "type=bind,source=$package,target=/app/output,readonly" \
  "$image" -c 'set -euo pipefail
python3 - <<'"'"'PY'"'"'
import sys
import torch
import torchaudio
print("SAPC_BASE_ENVIRONMENT", sys.executable, torch.__version__, torchaudio.__version__, flush=True)
PY
bash /app/output/setup.sh' 2>&1 | tee "$report_dir/${variant}_container_smoke.log"
