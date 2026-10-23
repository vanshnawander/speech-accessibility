#!/usr/bin/env bash
# Cut students from a trained Modal run's best model and upload them as Modal inputs.
#
#   modal_runs/cut_and_upload.sh <parent run on Modal> <design> [<design> ...]
#   e.g. modal_runs/cut_and_upload.sh m15s m10s m5s
#
# Downloads runs/from_modal/<parent>/ (best model + logs), cuts each design locally
# (importance measured on local Train audio), and uploads it to
# /sapc_moonshine/inputs/<design>_cut_from_<parent>, the path the configs expect.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/vanshnawander/miniconda3/envs/fi-bench/bin/python
parent=$1; shift

timeout 900 $PY -m modal run modal_runs/app.py::download --run "$parent"
for design in "$@"; do
    out=runs/students/${design}_cut_from_${parent}
    CUDA_VISIBLE_DEVICES= $PY -m moonshine.student --parent "runs/from_modal/$parent/best" --design "$design" \
        --out "$out" > "runs/logs/cut_${design}.log" 2>&1
    grep '"parameters"' "runs/logs/cut_${design}.log"
    for file in "$out"/*; do
        timeout 600 $PY -m modal volume put -f sapc2-training-runs "$file" \
            "/sapc_moonshine/inputs/${design}_cut_from_${parent}/$(basename "$file")" > /dev/null
    done
    echo "uploaded $out"
done
