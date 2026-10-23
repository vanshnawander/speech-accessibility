"""Keep a training run going: restart it after crashes until it completes.

    nohup python -m moonshine.supervise --config configs/sft_continue_6gb.json --run runs/sft_continue_v1 \\
        > runs/logs/sft_continue_v1.log 2>&1 &

Each restart resumes from the run's latest checkpoint (see train.py). The supervisor stops when:
  - the run completes;
  - the run stopped on purpose: Ctrl-C/SIGTERM sent to the supervisor (forwarded to
    training, which checkpoints first) or the --max-hours budget ran out;
  - training crashes `--max-failures` times in a row without making progress, e.g. a
    batch that always runs out of GPU memory, or a config error. Restarting won't fix
    those, so they are left for a human.
"""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from .data import resolve


def latest_state(run_dir):
    path = run_dir / 'latest.json'
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--max-hours', type=float, default=None, help='passed on to each training attempt')
    parser.add_argument('--max-failures', type=int, default=3, help='consecutive crashes without progress')
    parser.add_argument('--retry-seconds', type=int, default=30)
    args = parser.parse_args()
    run_dir = resolve(args.run)

    command = [sys.executable, '-m', 'moonshine.train', '--config', str(args.config), '--run', str(args.run)]
    if args.max_hours:
        command += ['--max-hours', str(args.max_hours)]

    child = None
    stopping = False

    def forward_stop(signum, frame):
        nonlocal stopping
        stopping = True
        print(f'supervise: signal {signum}, asking training to checkpoint and stop', flush=True)
        if child and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, forward_stop)
    signal.signal(signal.SIGTERM, forward_stop)

    failures = 0
    attempt = 0
    while True:
        attempt += 1
        before = latest_state(run_dir)
        step_before = before['step'] if before else -1
        print(f'supervise: attempt {attempt}, starting at step {max(step_before, 0)}', flush=True)
        child = subprocess.Popen(command, cwd=resolve('.'))
        code = child.wait()

        after = latest_state(run_dir)
        state = after['state'] if after else None
        if state == 'complete':
            print('supervise: run complete', flush=True)
            return
        if stopping or state in ('stopped', 'time_slice'):
            print(f'supervise: run stopped on purpose (state={state}); not restarting', flush=True)
            return

        made_progress = after is not None and after['step'] > step_before
        failures = 0 if made_progress else failures + 1
        print(f'supervise: training exited with code {code} at step {after["step"] if after else None}; '
              f'{failures} consecutive failure(s) without progress', flush=True)
        if failures >= args.max_failures:
            print('supervise: giving up; check the log for the repeated error', flush=True)
            sys.exit(1)
        time.sleep(args.retry_seconds)
        if stopping:
            return


if __name__ == '__main__':
    main()
