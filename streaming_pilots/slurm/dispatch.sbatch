#!/bin/bash
#SBATCH --job-name=asr_dispatch
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=4-00:00:00
#SBATCH --output=results/slurm/%j_dispatch.out
#SBATCH --error=results/slurm/%j_dispatch.err
# Keeps every GPU slot busy without anyone watching the queue (2026-11-16..18 the GPUs sat idle for
# ~2.4 days after the v3 arms ended). Every 5 minutes: if this user has fewer than MAX GPU jobs
# (running or pending), submit the oldest queued job. Queue entries are slurm/queue/<name>.args,
# one pilot.sbatch argument per line (first line = pilot name), taken in name order and moved to
# slurm/queue/started/ (mv is atomic, so two dispatchers can never submit the same entry).
# Lines starting with # are not arguments. Exits when the queue is empty. Usage: sbatch slurm/dispatch.sbatch [MAX_GPU_JOBS=4]
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
MAX="${1:-4}"
[[ "$MAX" =~ ^[1-4]$ ]] || { echo "ERROR: MAX_GPU_JOBS must be 1-4"; exit 2; }
mkdir -p slurm/queue/started
while true; do
  next=$(ls slurm/queue/*.args 2>/dev/null | sort | head -1)
  if [[ -z "$next" ]]; then echo "$(date -u +%FT%TZ) queue empty; exiting"; exit 0; fi
  running=$(squeue -h -u "$USER" -o "%b" | grep -c gpu || true)
  # Optional line "#wait_for=<jobid>,<jobid>": hold the entry until those jobs have left the queue
  # (e.g. so a "best:" base model is chosen only after every candidate run has finished).
  waiting=""
  for j in $(grep -m1 '^#wait_for=' "$next" | cut -d= -f2 | tr ',' ' '); do
    squeue -h -u "$USER" -o "%i" | grep -qx "$j" && waiting="$waiting $j"
  done
  if [[ -n "$waiting" ]]; then sleep 300; continue; fi
  if (( running < MAX )) && mv "$next" slurm/queue/started/ 2>/dev/null; then
    f="slurm/queue/started/$(basename "$next")"
    mapfile -t ARGS < <(grep -v -e '^[[:space:]]*$' -e '^#' "$f")
    if out=$(sbatch slurm/pilot.sbatch "${ARGS[@]}" 2>&1); then
      echo "$(date -u +%FT%TZ) $(basename "$f"): $out"
    else
      echo "$(date -u +%FT%TZ) $(basename "$f"): sbatch failed ($out); returned to queue"
      mv "$f" slurm/queue/
      sleep 300
    fi
    continue  # fill all free slots at once
  fi
  sleep 300
done
