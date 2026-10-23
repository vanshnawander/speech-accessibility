"""Start (or resume) a training run on the *deployed* Modal app, fully server-side.

    modal deploy modal_runs/app.py                       # once, and after any code change
    python modal_runs/launch.py --config modal_runs/configs/m15s2.json --run m15s2 --max-hours 2.6

Why not `modal run --detach`: those runs are tied to the local client. When this machine's
connection dropped ("Deadline exceeded"), Modal stopped both running jobs. A spawned call on a
deployed app keeps running no matter what happens locally. Progress: `modal run
modal_runs/app.py::status --run <run>`.
"""
import argparse
import json
from pathlib import Path

import modal

SAPC = Path(__file__).resolve().parents[1]
MAX_HOURS_PER_RUN = 8.5  # total budget is $60 at L40S prices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--max-hours', type=float, required=True)
    parser.add_argument('--gpu', default='l40s', choices=('l40s', 'h100', 'a100'))
    args = parser.parse_args()
    if args.max_hours > MAX_HOURS_PER_RUN:
        raise ValueError(f'--max-hours above {MAX_HOURS_PER_RUN} is not allowed')

    settings = json.loads((SAPC / args.config).read_text())
    settings.pop('benchmark_policies', None)
    function_name = {'l40s': 'run_training', 'h100': 'run_training_h100', 'a100': 'run_training_a100'}[args.gpu]
    run_training = modal.Function.from_name('sapc-moonshine', function_name)
    call = run_training.spawn(settings, args.run, args.max_hours)
    record = {'run': args.run, 'config': args.config, 'gpu': args.gpu, 'max_hours': args.max_hours,
              'function_call_id': call.object_id}
    log = SAPC / 'runs/logs/modal_launches.jsonl'
    with log.open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
