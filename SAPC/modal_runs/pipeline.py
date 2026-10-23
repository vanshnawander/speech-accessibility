"""Queue the remaining ladder work so it runs without anyone watching.

    nohup python modal_runs/pipeline.py > runs/logs/pipeline.log 2>&1 &

Steps (each waits for what it needs, and is skipped if already done; safe to rerun):
  m10s done on Modal, local GPU free -> cut and train locally, one rung at a time:
      m10s -> m7g -> m5g -> m3g -> m2s -> m1s   (each distilled from m15s2)

Every Modal launch first checks total Modal spend against the budget. Spend is estimated from
the GPU hours each run records in budget.json (L40S plus CPU/memory, about $2.60 per hour)
plus the CPU and benchmark jobs run before this script (OVERHEAD_USD).
"""
import json
from pathlib import Path
import subprocess
import time

import modal

SAPC = Path(__file__).resolve().parents[1]
PY = '/home/vanshnawander/miniconda3/envs/fi-bench/bin/python'
BUDGET_USD = 60.0
USD_PER_GPU_HOUR = 2.6
OVERHEAD_USD = 4.0
volume = modal.Volume.from_name('sapc2-training-runs')


def log(message):
    print(time.strftime('%H:%M:%S', time.gmtime()), message, flush=True)


def remote_json(path):
    try:
        return json.loads(b''.join(volume.read_file(path)))
    except Exception:
        return None


def remote_state(run):
    latest = remote_json(f'sapc_moonshine/runs/{run}/latest.json')
    return latest['state'] if latest else None


def spent_usd():
    hours = 0.0
    for entry in volume.listdir('sapc_moonshine/runs'):
        budget = remote_json(f'{entry.path}/budget.json')
        if budget:
            hours += budget['gpu_hours_used']
    return OVERHEAD_USD + hours * USD_PER_GPU_HOUR


def wait_for(description, condition, every=60):
    log(f'waiting: {description}')
    while not condition():
        time.sleep(every)
    log(f'done: {description}')


def run(command):
    log('running: ' + ' '.join(command))
    subprocess.run(command, cwd=SAPC, check=True)


def launch_modal(config, run_name, max_hours):
    """Start a Modal run unless it already completed or would exceed the budget."""
    if remote_state(run_name) == 'complete':
        log(f'{run_name} already complete; skipping')
        return
    projected = spent_usd() + max_hours * USD_PER_GPU_HOUR
    if projected > BUDGET_USD:
        log(f'NOT launching {run_name}: projected spend ${projected:.1f} exceeds ${BUDGET_USD:.0f}')
        return
    log(f'launching {run_name} (spent so far about ${spent_usd():.1f}, this run at most ${max_hours * USD_PER_GPU_HOUR:.1f})')
    run([PY, 'modal_runs/launch.py', '--config', config, '--run', run_name, '--max-hours', str(max_hours)])


def local_gpu_free():
    busy = subprocess.run(['pgrep', '-f', 'moonshine.train --config'], capture_output=True).returncode == 0
    return not busy


def train_locally(config, run_dir):
    latest = SAPC / run_dir / 'latest.json'
    if latest.exists() and json.loads(latest.read_text())['state'] == 'complete':
        log(f'{run_dir} already complete; skipping')
        return
    run([PY, '-m', 'moonshine.supervise', '--config', config, '--run', run_dir])


LOCAL_RUNGS = [  # (design, parent folder): each rung is cut from the previous trained rung
    ('m7g', 'runs/from_modal/m10s/best'),
    ('m5g', 'runs/ladder/m7g/best'),
    ('m3g', 'runs/ladder/m5g/best'),
    ('m2s', 'runs/ladder/m3g/best'),
    ('m1s', 'runs/ladder/m2s/best'),
]


def local_config(design, parent_init):
    """Local distillation config for one rung: 1 epoch, teacher m15s2 (same 1,024-token tokenizer)."""
    config = json.loads((SAPC / 'configs/ladder/m2s_local.json').read_text())
    config.update({'init': parent_init, 'epochs': 1})
    path = SAPC / f'configs/ladder/{design}_local.json'
    path.write_text(json.dumps(config, indent=2))
    return str(path.relative_to(SAPC))


def main():
    # Steps 1-2 (Base epoch 2, m10s/m5s on Modal) ran in the first version of this script.
    # m5s, cut from m15s2 in a single big step, stalled at ~86% WER and was cancelled, so the
    # small models now follow a gradual local chain from the trained m10s.
    wait_for('m10s complete', lambda: remote_state('m10s') in ('complete', 'time_slice'), every=120)
    run([PY, '-m', 'modal', 'run', 'modal_runs/app.py::download', '--run', 'm10s'])
    for design, parent in LOCAL_RUNGS:
        wait_for('local GPU free', local_gpu_free)
        student = f'runs/students/{design}_cut_from_{Path(parent).parent.name}'
        if not (SAPC / student).exists():
            run([PY, '-m', 'moonshine.student', '--parent', parent, '--design', design, '--out', student])
        train_locally(local_config(design, student), f'runs/ladder/{design}')
    log('pipeline finished')


if __name__ == '__main__':
    main()
