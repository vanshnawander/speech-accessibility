#!/usr/bin/env bash
# Watch the Ada GPU queue from the desktop (through the policy broker) and log events that need action:
#   FAIL      a job ended FAILED / TIMEOUT / OUT_OF_MEMORY / CANCELLED / NODE_FAIL (+ last log lines)
#   IDLE      fewer than 4 GPU jobs running while queue entries are waiting
#   IDLE_EMPTY fewer than 4 GPU jobs running and the queue is empty (new work must be queued)
#   QUOTA     /home2 has less than 1.5 GB free
#   BROKER    Ada could not be reached
# Events go to results/watch/events.log; a heartbeat line to results/watch/status.
# Usage: nohup tools/ada_watch.sh [interval_seconds] &
set -u
INTERVAL="${1:-600}"
SP="$HOME/Documents/speech-accessibility/streaming_pilots"
W="$SP/results/watch"; mkdir -p "$W"
EV="$W/events.log"; SEEN="$W/seen_jobs"; touch "$SEEN"
START="${ADA_WATCH_SINCE:-$(date +%Y-%m-%dT%H:%M)}"
R() { cd "$HOME/Documents/autonomus-agent" && timeout 150 "$HOME/miniconda3/bin/conda" run --no-capture-output -n research-agents \
      python orchestrator/server_inventory.py --file servers.json run iiith-ada-asr -- "$@" 2>/dev/null | grep -v "password will expire"; }
ev() { echo "$(date '+%F %T') $*" >> "$EV"; }
idle_strikes=0
while true; do
  now=$(date '+%F %T')
  sq=$(R squeue -u vansh.nawander -o "%i %j %T %b")
  # The header line is always printed, so an empty answer means the broker call failed, not "no jobs".
  if ! echo "$sq" | grep -q "JOBID"; then
    ev "BROKER cannot reach Ada (squeue failed)"; sleep "$INTERVAL"; continue
  fi
  sq=$(echo "$sq" | grep -v "JOBID")
  gpus=$(echo "$sq" | grep -c "gpu" || true)
  queued=$(R ls slurm/queue | grep -c '\.args$' || true)
  # Terminal job states since the watch started.
  R sacct -n -X -u vansh.nawander -S "$START" -o JobID%10,JobName%12,State%16,Elapsed,ExitCode | while read -r id name state elapsed code; do
    [[ -z "${id:-}" ]] && continue
    grep -qx "$id" "$SEEN" && continue
    case "$state" in
      FAILED*|TIMEOUT*|OUT_OF_ME*|CANCELLED*|NODE_FAIL*|PREEMPTED*|BOOT_FAIL*|DEADLINE*)
        echo "$id" >> "$SEEN"
        kind=pilot; [[ "$name" == asr_fetch ]] && kind=fetch_data
        tailtxt=$(R tail -n 4 "results/slurm/${id}_${kind}.err" | tr '\n' ' ' | cut -c1-400)
        outtxt=$(R tail -n 3 "results/slurm/${id}_${kind}.out" | tr '\n' ' ' | cut -c1-300)
        ev "FAIL job=$id name=$name state=$state elapsed=$elapsed exit=$code | err: $tailtxt | out: $outtxt" ;;
      COMPLETED*) echo "$id" >> "$SEEN"; ev "DONE job=$id name=$name elapsed=$elapsed" ;;
    esac
  done
  if (( gpus < 4 )); then
    idle_strikes=$((idle_strikes + 1))
    # Two checks in a row with a free GPU: either fill_queue did not refill it (entries waiting), or
    # the queue ran dry and new work must be queued. Both are alerts: an idle GPU is never fine.
    if (( idle_strikes >= 2 )); then
      if (( queued > 0 )); then ev "IDLE gpu_jobs=$gpus queued_entries=$queued (not refilled for 2 checks)"
      else ev "IDLE_EMPTY gpu_jobs=$gpus queued_entries=0 (queue ran dry: queue new runs)"; fi
    fi
  else
    idle_strikes=0
  fi
  free=$(R df -BM /home2/vansh.nawander | tail -1 | awk '{print $4}' | tr -d M)
  [[ -n "$free" && "$free" =~ ^[0-9]+$ && "$free" -lt 1536 ]] && ev "QUOTA /home2 free=${free}MB"
  echo "$now gpu_jobs=$gpus queued=$queued free_mb=${free:-?}" > "$W/status"
  sleep "$INTERVAL"
done
