"""Watch a Modal training run and print one line whenever something worth knowing happens.

    python modal_runs/watch.py --run cohere_rl_v1 [--every 120]

Reads the run's events.jsonl, latest.json and budget.json from the volume. Prints:
  - every new Dev evaluation (WER/CER, new best or not);
  - every `--summary-every` updates, a one-line summary: step, loss, reward, sample WER,
    KL to the reference, recordings with RL signal, gradient norm, GPU utilization, ETA;
  - WARN lines for anomalies: non-finite or exploding loss/gradient, many capped (runaway)
    samples, KL drifting, no recording with signal, GPU utilization below 50%, no new
    update for `--stall-minutes`, the run leaving the 'training' state, budget exhaustion.
Exits when the run completes or stops. Each printed line is meant to be a notification.
"""
import argparse
from datetime import datetime, timezone
import json
import time

import modal

volume = modal.Volume.from_name('sapc2-training-runs')


def read_json_lines(path):
    try:
        return [json.loads(line) for line in b''.join(volume.read_file(path)).decode().splitlines() if line.strip()]
    except Exception:
        return []


def read_json(path):
    try:
        return json.loads(b''.join(volume.read_file(path)))
    except Exception:
        return None


def say(message):
    print(datetime.now(timezone.utc).strftime('%H:%M'), message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True)
    parser.add_argument('--every', type=int, default=120, help='poll interval in seconds')
    parser.add_argument('--summary-every', type=int, default=50, help='print a training summary every N updates')
    parser.add_argument('--stall-minutes', type=float, default=15)
    parser.add_argument('--until-complete', action='store_true',
                        help="keep watching through 'stopped'/'time_slice' states (a resumed run keeps the old "
                             "state in latest.json until its first new checkpoint)")
    args = parser.parse_args()
    folder = f'sapc_moonshine/runs/{args.run}'

    seen = 0
    last_summary_step = -1
    last_new_event_time = time.monotonic()
    stall_warned = False
    say(f'watching {args.run}')
    while True:
        events = read_json_lines(f'{folder}/events.jsonl')
        new = events[seen:]
        seen = len(events)
        if new:
            last_new_event_time = time.monotonic()
            stall_warned = False
        updates = [e for e in new if e['event'] == 'update']
        for e in new:
            if e['event'] == 'dev_eval':
                say(f"DEV step {e['step']} {e['tag']}: WER {100*e['wer']:.2f}% CER {100*e['cer']:.2f}%"
                    f"{' NEW BEST' if e.get('new_best') else ''}; capped {e.get('capped_outputs')}, empty {e.get('empty_outputs')}")
            elif e['event'] == 'start':
                say(f"started (resumed={e.get('resumed')}) at step {e['step']}, updates per epoch {e.get('updates_per_epoch')}")
            elif e['event'] in ('eval_contract_changed', 'encoder_frozen', 'encoder_unfrozen', 'complete'):
                say(f"{e['event']} {json.dumps({k: v for k, v in e.items() if k not in ('event', 'utc')})[:200]}")
        for e in updates:
            problems = []
            loss, grad = e.get('loss'), e.get('grad_norm')
            if loss is None or loss != loss or abs(loss) > 1e4:
                problems.append(f'loss {loss}')
            if grad is not None and grad > 50:
                problems.append(f'grad_norm {grad:.1f}')
            if e.get('capped_samples') and e.get('recordings') and e['capped_samples'] > 0.2 * e['recordings'] * 4:
                problems.append(f"capped_samples {e['capped_samples']}")
            if e.get('kl_to_reference') is not None and abs(e['kl_to_reference']) > 0.5:
                problems.append(f"kl {e['kl_to_reference']:.3f}")
            if e.get('recordings_with_signal') == 0:
                problems.append('no recording with RL signal')
            if e.get('gpu_util_mean') is not None and e['gpu_util_mean'] < 50:
                problems.append(f"gpu util {e['gpu_util_mean']}%")
            if problems:
                say(f"WARN step {e['step']}: " + '; '.join(problems))
        if updates:
            e = updates[-1]
            if e['step'] // args.summary_every > last_summary_step // args.summary_every:
                last_summary_step = e['step']
                parts = [f"step {e['step']}/{e.get('updates_in_epoch')} (epoch {e.get('epoch')})", f"loss {e['loss']:.3f}"]
                for key, label, fmt in (('reward', 'reward', '{:.3f}'), ('sample_wer', 'sample WER', '{:.3f}'),
                                        ('kl_to_reference', 'KL', '{:.4f}'), ('recordings_with_signal', 'with signal', '{}'),
                                        ('grad_norm', 'grad', '{:.2f}'), ('gpu_util_mean', 'GPU', '{}%'),
                                        ('seconds_per_update', 's/update', '{}'), ('eta_run', 'ETA', '{}')):
                    if e.get(key) is not None:
                        parts.append(f'{label} ' + fmt.format(e[key]))
                say(', '.join(parts))
        latest = read_json(f'{folder}/latest.json')
        state = latest and latest.get('state')
        ended_states = ('complete',) if args.until_complete else ('complete', 'stopped', 'time_slice')
        if state in ended_states:
            budget = read_json(f'{folder}/budget.json') or {}
            say(f"run ended with state {state} at step {latest['step']}; best {latest.get('best') and {k: latest['best'][k] for k in ('step', 'wer', 'cer')}}; "
                f"GPU hours {budget.get('gpu_hours_used')}")
            return
        if time.monotonic() - last_new_event_time > args.stall_minutes * 60 and not stall_warned:
            say(f'WARN no new events for {args.stall_minutes:.0f} minutes (state {state})')
            stall_warned = True
        time.sleep(args.every)


if __name__ == '__main__':
    main()
