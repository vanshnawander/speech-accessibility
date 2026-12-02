# Shared setup for the streaming pilot jobs on Ada. Sourced by the sbatch scripts.
set -euo pipefail
WORKDIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! "$WORKDIR" =~ ^/(home2|share1)/vansh\.nawander/ ]]; then
  echo "ERROR: workdir $WORKDIR is outside the verified Ada storage roots"; exit 1
fi
cd "$WORKDIR"
if [[ -f /etc/profile.d/modules.sh ]]; then source /etc/profile.d/modules.sh
elif [[ -f /usr/share/Modules/init/bash ]]; then source /usr/share/Modules/init/bash
else echo "ERROR: Environment Modules init script not found"; exit 1; fi
module load u22/python/3.12.4
module load u22/cuda/12.4
# Fallback for numba's toolkit search: use the loaded CUDA 12.4 module, never a newer system CUDA.
if command -v nvcc >/dev/null; then export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"; export CUDA_PATH="$CUDA_HOME"; fi
export ENV_DIR="$WORKDIR/.venv"
export HF_HOME="$WORKDIR/.hf"
export TORCH_HOME="$WORKDIR/.torch"
export PYTHONPATH="$WORKDIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export EVAL_ROOT="$WORKDIR/data"
record_job() {  # name -> results/slurm/<jobid>_<name>.json
  mkdir -p results/slurm
  cat > "results/slurm/${SLURM_JOB_ID:-manual}_$1.json" <<JSON
{"job_id": "${SLURM_JOB_ID:-}", "name": "$1", "partition": "${SLURM_JOB_PARTITION:-}",
 "account": "${SLURM_JOB_ACCOUNT:-}", "qos": "${SLURM_JOB_QOS:-}", "node": "${SLURMD_NODENAME:-}",
 "gpus": "${CUDA_VISIBLE_DEVICES:-}", "cpus": "${SLURM_CPUS_PER_TASK:-}", "mem": "${SLURM_MEM_PER_NODE:-}",
 "time_limit": "${SLURM_JOB_TIMELIMIT:-}", "started_utc": "$(date -u +%FT%TZ)", "args": "${*:2}"}
JSON
}
stage_train() {  # unpack data/shards/*.tar onto node-local disk; sets DATA_ROOT
  local src="$WORKDIR/data" scratch=""
  # Space needed = archives to unpack plus 10% (was a fixed 26 GB, which skipped usable nodes).
  local need_kb=$(du -ck "$src"/shards/*.tar "$src"/external/archives/train-clean-100.tar 2>/dev/null | tail -1 | cut -f1)
  local need_gb=$(( need_kb * 11 / 10 / 1048576 + 1 ))
  for d in /ssd_scratch /scratch "${TMPDIR:-}" /tmp; do
    [[ -n "$d" && -d "$d" && -w "$d" ]] || continue
    local free_gb=$(( $(df -Pk "$d" | awk 'NR==2{print $4}') / 1048576 ))
    if (( free_gb >= need_gb )); then scratch="$d/${USER}/sapc_${SLURM_JOB_ID:-manual}"; break; fi
  done
  if ! compgen -G "$src/shards/*.tar" >/dev/null; then
    echo "stage_train: no shards; using $src directly"; export DATA_ROOT="$src"; return
  fi
  if [[ -z "$scratch" ]]; then
    # Training audio exists only inside the shards; reading $src would fail on the first file.
    echo "ERROR stage_train: no local disk on $(hostname) has ${need_gb} GB free"; df -h /ssd_scratch /scratch /tmp 2>/dev/null; exit 4
  fi
  mkdir -p "$scratch"
  # Remove only this job's private staging copy when the job ends.
  trap 'rm -rf -- "'"$scratch"'"' EXIT
  local t0=$SECONDS
  cp "$src"/*.jsonl "$scratch"/
  ln -s "$src/dev" "$scratch/dev"
  for t in "$src"/shards/*.tar; do tar -xf "$t" -C "$scratch"; done
  if [[ -f "$src/external/archives/train-clean-100.tar" ]]; then
    mkdir -p "$scratch/external" && tar -xf "$src/external/archives/train-clean-100.tar" -C "$scratch/external"
  fi
  echo "stage_train: unpacked $(ls "$src"/shards/*.tar | wc -l) shards to $scratch in $((SECONDS - t0)) s"
  export DATA_ROOT="$scratch"
}
wait_for_env() {  # block (up to 2 h) until a setup_env job has reported ENV_SETUP_OK
  local waited=0
  until grep -qs ENV_SETUP_OK results/slurm/*_setup_env.out && [[ -x "$ENV_DIR/bin/python" ]]; do
    (( waited >= 7200 )) && { echo "ERROR: environment not ready after 2 h"; exit 3; }
    sleep 60; waited=$((waited + 60))
  done
  echo "environment ready after ${waited}s wait"
}
fill_queue() {  # submit queued pilot jobs (slurm/queue/*.args) into free GPU slots; see slurm/dispatch.sbatch
  # $1 = GPU jobs of this user to discount (1 when called by a job that is about to end).
  # Entries go in name order; one whose #wait_for jobs are still queued is skipped (not blocking).
  local max=4 discount="${1:-0}" next f running waiting j out cand
  mkdir -p slurm/queue/started
  while true; do
    # Only RUNNING/PENDING jobs hold or will hold a GPU; cancelled or finished jobs linger in squeue as
    # COMPLETING (CG) for a while and must not count (a cancel once blocked the refill: 2026-11-22).
    running=$(( $(squeue -h -u "$USER" -t RUNNING,PENDING -o "%b" | grep -c gpu || true) - discount ))
    (( running < max )) || return 0
    next=""
    for cand in $(ls slurm/queue/*.args 2>/dev/null | sort); do
      waiting=""
      for j in $(grep -m1 '^#wait_for=' "$cand" | cut -d= -f2 | tr ',' ' '); do
        [[ "$j" == "${SLURM_JOB_ID:-}" ]] && continue  # the job calling this is about to end
        squeue -h -u "$USER" -o "%i" | grep -qx "$j" && waiting="$waiting $j"
      done
      if [[ -z "$waiting" ]]; then next="$cand"; break; fi
    done
    [[ -n "$next" ]] || return 0
    mv "$next" slurm/queue/started/ 2>/dev/null || continue
    f="slurm/queue/started/$(basename "$next")"
    mapfile -t QARGS < <(grep -v -e '^[[:space:]]*$' -e '^#' "$f")
    if out=$(sbatch slurm/pilot.sbatch "${QARGS[@]}" 2>&1); then
      echo "queue: $(basename "$f"): $out"
    else
      echo "queue: $(basename "$f"): sbatch failed ($out); returned to queue"; mv "$f" slurm/queue/; return 0
    fi
  done
}
