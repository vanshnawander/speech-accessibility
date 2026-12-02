#!/bin/bash
#SBATCH --job-name=asr_pilot
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
# gnode012: local disks 100% full (other users). gnode066, gnode011, gnode042: torch CUDA init fails (jobs 60392, 108769, 111555).
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066
# 22G keeps the job at 8 CPUs: Ada converts memory into CPUs (32G was charged as 12), and the
# per-user CPU cap then allowed only three GPU jobs at once.
#SBATCH --mem=22G
# QoS medium allows 5760 min (4 days) per job; one long job per run avoids checkpoint hand-overs.
#SBATCH --time=2-00:00:00
#SBATCH --output=results/slurm/%j_pilot.out
#SBATCH --error=results/slurm/%j_pilot.err
# Usage: sbatch slurm/pilot.sbatch <pilot_module> [--chain=N] [args...]
# --chain=N (N <= 10): if the pilot stops with its run unfinished (exit code 75, p1_adapt --run-dir),
# this job submits the next job of the same run itself, at most N more times. A long run then no
# longer depends on anyone watching the queue.
# Only modules under pilots/ named p<digit>_* may run; resources are fixed above.
source slurm/common.sh
PILOT="${1:-}"; shift || true
if [[ ! "$PILOT" =~ ^p[0-9][a-z0-9_]*$ ]] || [[ ! -f "pilots/${PILOT}.py" ]]; then
  echo "ERROR: unknown pilot '$PILOT'"; exit 2
fi
CHAIN=0
if [[ "${1:-}" =~ ^--chain=([0-9]+)$ ]]; then CHAIN="${BASH_REMATCH[1]}"; shift; fi
(( CHAIN > 10 )) && CHAIN=10
export SAPC_CHAIN_LEFT="$CHAIN"
record_job "$PILOT" "chain=$CHAIN" "$@"
fill_queue 0 || true  # other GPU slots may be free: start queued jobs now
wait_for_env
# Only training pilots (p1*) read the staged copy; evaluation pilots read data/ directly.
if [[ "$PILOT" == p1* ]]; then stage_train; else export DATA_ROOT="$WORKDIR/data"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# nvidia-smi can list a GPU that CUDA cannot initialise; fail in seconds, naming the node.
if ! "$ENV_DIR/bin/python" -c "import torch; torch.zeros(1).cuda()" 2>/dev/null; then
  echo "ERROR: CUDA init failed on $(hostname); add it to --exclude"; exit 5
fi
# GPU utilization and memory once a minute, to check the GPU is actually kept busy.
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
  > "results/slurm/${SLURM_JOB_ID:-manual}_gpu.csv" 2>/dev/null &
SMI_PID=$!
set +e
"$ENV_DIR/bin/python" -m "pilots.${PILOT}" "$@"
rc=$?
set -e
kill "$SMI_PID" 2>/dev/null || true
# This GPU is about to be free: start the next queued job(s) unless this run continues itself.
(( rc == 75 && CHAIN > 0 )) || fill_queue 1 || true
if (( rc == 75 )); then
  if (( CHAIN > 0 )); then
    echo "chain: run unfinished; submitting the next job ($((CHAIN - 1)) more allowed)"
    sbatch slurm/pilot.sbatch "$PILOT" "--chain=$((CHAIN - 1))" "$@" || echo "ERROR: chain resubmission failed"
  else
    echo "chain: run unfinished and no chain budget left"
  fi
  echo "PILOT_EXIT_PARTIAL $PILOT"
  exit 0
fi
(( rc == 0 )) || exit "$rc"
echo "PILOT_EXIT_OK $PILOT"
