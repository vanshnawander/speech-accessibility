#!/usr/bin/env bash
# Keep the local results website current (http://127.0.0.1:8090):
#   every INTERVAL s: pull light results from Ada (no models/checkpoints/per-utterance files),
#   record running jobs, start the next pending full-Dev CPU evaluation if none is running,
#   rebuild site/. The web server is a plain python http.server bound to localhost.
# Usage: nohup tools/site_loop.sh [interval_seconds] > results/site_loop.log 2>&1 &
set -u
INTERVAL="${1:-1200}"
SP="$HOME/Documents/speech-accessibility/streaming_pilots"
PY="$HOME/miniconda3/envs/asr-cpu/bin/python"
B() { cd "$HOME/Documents/autonomus-agent" && timeout 900 "$HOME/miniconda3/bin/conda" run --no-capture-output -n research-agents \
      python orchestrator/server_inventory.py --file servers.json "$@" 2>/dev/null | grep -v "password will expire"; }
cd "$SP"
if ! curl -s -o /dev/null http://127.0.0.1:8090/; then
  (cd "$SP/site" && nohup "$PY" -m http.server 8090 --bind 0.0.0.0 > "$SP/results/site_http.log" 2>&1 &)
fi
while true; do
  # One full-Dev evaluation at a time (CPU moderation); the runner itself picks the best pending model.
  # Record the runner's own PID (not a wrapper subshell, which shows the same command line as this loop).
  if [[ ! -f "$SP/results/fulldev_running.pid" ]] || ! kill -0 "$(cat "$SP/results/fulldev_running.pid")" 2>/dev/null; then
    cd "$SP"
    nohup "$PY" tools/fulldev_runner.py > "$SP/results/fulldev_runner.log" 2>&1 &
    echo $! > "$SP/results/fulldev_running.pid"
  fi
  echo "$(date '+%F %T') sync"
  B pull iiith-ada-asr "$SP/ada_mirror" results --exclude '*.nemo' --exclude '*.ckpt' --exclude 'train_log.jsonl' \
    --exclude 'configs/' --exclude '*.partial' --exclude 'export/' --exclude 'slurm/' --exclude 'watch/' > /dev/null
  B pull iiith-ada-asr "$SP/ada_mirror" slurm/queue > /dev/null
  sq=$(B run iiith-ada-asr -- squeue -u vansh.nawander -o "%i %j %T %M")
  echo "$sq" | grep -q JOBID && echo "$sq" | grep -v JOBID > "$SP/ada_mirror/squeue.txt"
  (cd "$SP" && "$PY" tools/fulldev_runner.py --dry-run > /dev/null 2>&1)
  (cd "$SP" && "$PY" tools/build_site.py)
  if ! curl -s -o /dev/null http://127.0.0.1:8090/; then
    (cd "$SP/site" && nohup "$PY" -m http.server 8090 --bind 0.0.0.0 > "$SP/results/site_http.log" 2>&1 &)
  fi
  sleep "$INTERVAL"
done
