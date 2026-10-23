"""Summarize a training run: is the model still improving?

    python -m moonshine.progress --run runs/sft_continue_v1

Prints the Dev WER/CER curve (marking each new best), the mean training loss over
consecutive windows of updates, the current position, and the ETA for the epoch and the
whole run.
"""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

from .data import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--window', type=int, default=200, help='updates per training-loss average')
    args = parser.parse_args()

    events = [json.loads(line) for line in (resolve(args.run) / 'events.jsonl').open()]
    updates = [e for e in events if e['event'] == 'update']
    evaluations = [e for e in events if e['event'] == 'dev_eval']

    print('Dev (quick scorer)')
    print(f'{"step":>8} {"tag":<14} {"WER %":>7} {"CER %":>7}  best?')
    for e in evaluations:
        print(f'{e["step"]:>8} {e["tag"]:<14} {100 * e["wer"]:7.2f} {100 * e["cer"]:7.2f}  {"*" if e["new_best"] else ""}')

    print(f'\nTraining loss, mean per {args.window} updates')
    print(f'{"steps":>15} {"loss":>8} {"lr":>10}')
    for start in range(0, len(updates), args.window):
        window = updates[start:start + args.window]
        loss = sum(e['loss'] for e in window) / len(window)
        print(f'{window[0]["step"]:>7}-{window[-1]["step"]:<7} {loss:8.4f} {window[-1]["lr"]:10.2e}')

    if updates:
        last = updates[-1]
        print(f'\nNow: epoch {last["epoch"]}, update {last["cursor"]}/{last["updates_in_epoch"]}, '
              f'step {last["step"]}, peak GPU {last["peak_gpu_gb"]} GB')
        if 'eta_run' in last:
            per_update, epoch_left, run_left = last['seconds_per_update'], last['eta_epoch'], last['eta_run']
            finish = last['eta_finish_utc']
        else:
            # Older logs have no ETA fields: estimate from the plan in the latest start event.
            plan = [e for e in events if e['event'] == 'start'][-1]['updates_per_epoch']
            recent = updates[-50:]
            per_update = sum(e['update_seconds'] for e in recent) / len(recent)
            updates_left_in_epoch = last['updates_in_epoch'] - last['cursor']
            updates_left = updates_left_in_epoch + sum(plan[last['epoch']:])
            epoch_left = f'{per_update * updates_left_in_epoch / 3600:.1f}h'
            run_left = f'{per_update * updates_left / 3600:.1f}h'
            finish_time = datetime.fromisoformat(last['utc']) + timedelta(seconds=per_update * updates_left)
            finish = finish_time.strftime('%Y-%m-%d %H:%M')
            per_update = round(per_update, 2)
        print(f'ETA: {per_update} s/update, {epoch_left} left in this epoch, '
              f'{run_left} left in the run (finishes about {finish} UTC; as of the last log line)')


if __name__ == '__main__':
    main()
