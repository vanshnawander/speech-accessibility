"""Train the small-model chain on Modal, one rung at a time, unattended.

    nohup python modal_runs/ladder_pipeline.py > runs/logs/ladder_pipeline.log 2>&1 &

Chain (each rung is cut from the previous *trained* rung and distilled from m15s2, which shares
the 1,024-token tokenizer):  m10s -> m7g -> m5g -> m3g -> m2s -> m1s

Per rung: cut locally (CPU) from the parent's downloaded best model, upload the cut, launch one
epoch on Modal (L40S), wait, download. Rungs already complete on Modal are skipped, so the
script is safe to rerun. Stops if a rung ends worse than STOP_IF_WORSE_THAN (a broken cut
should not become the next parent).
"""
import json
from pathlib import Path
import subprocess
import time

import modal

SAPC = Path(__file__).resolve().parents[1]
PY = '/home/vanshnawander/miniconda3/envs/fi-bench/bin/python'
TEACHER_ON_MODAL = '/runs/sapc_moonshine/runs/m15s2/best'
RUNGS = ['m7g', 'm5g', 'm3g', 'm2s', 'm1s']
PARENT_OF = {'m7g': 'm10s', 'm5g': 'm7g', 'm3g': 'm5g', 'm2s': 'm3g', 'm1s': 'm2s'}
MAX_HOURS = {'m7g': 1.6, 'm5g': 1.4, 'm3g': 1.3, 'm2s': 1.2, 'm1s': 1.2}
STOP_IF_WORSE_THAN = 0.80  # Dev-1000 WER; m5s (a too-large cut) stalled at 0.86
volume = modal.Volume.from_name('sapc2-training-runs')


def log(message):
    print(time.strftime('%H:%M:%S', time.gmtime()), message, flush=True)


def run(command):
    log('running: ' + ' '.join(str(c) for c in command))
    subprocess.run(command, cwd=SAPC, check=True)


def remote_latest(run_name):
    try:
        return json.loads(b''.join(volume.read_file(f'sapc_moonshine/runs/{run_name}/latest.json')))
    except Exception:
        return None


def rung_config(rung, student_name):
    config = json.loads((SAPC / 'modal_runs/configs/m10s.json').read_text())
    config.update({'init': f'/runs/sapc_moonshine/inputs/{student_name}', 'teacher': TEACHER_ON_MODAL,
                   'kd_weight': 0.5, 'peak_lr': 5e-5, 'epochs': 1, 'warmup_updates': 100, 'seed': 20261030})
    path = SAPC / f'modal_runs/configs/{rung}.json'
    path.write_text(json.dumps(config, indent=2))
    return str(path.relative_to(SAPC))


def upload(folder, name):
    for file in sorted((SAPC / folder).iterdir()):
        run(['timeout', '600', PY, '-m', 'modal', 'volume', 'put', '-f', 'sapc2-training-runs', str(file),
             f'/sapc_moonshine/inputs/{name}/{file.name}'])


def main():
    for rung in RUNGS:
        parent = PARENT_OF[rung]
        student_name = f'{rung}_cut_from_{parent}'
        latest = remote_latest(rung)
        if latest and latest['state'] == 'complete':
            log(f'{rung} already complete on Modal (best {latest["best"]})')
        else:
            parent_best = SAPC / 'runs/from_modal' / parent / 'best'
            if not parent_best.exists():
                run([PY, '-m', 'modal', 'run', 'modal_runs/app.py::download', '--run', parent])
            student = SAPC / 'runs/students' / student_name
            if not student.exists():
                run([PY, '-m', 'moonshine.student', '--parent', str(parent_best.relative_to(SAPC)),
                     '--design', rung, '--out', str(student.relative_to(SAPC))])
            if not (latest and latest['state'] in ('training', 'stopped', 'time_slice')):
                upload(student.relative_to(SAPC), student_name)
            run([PY, 'modal_runs/launch.py', '--config', rung_config(rung, student_name), '--run', rung,
                 '--max-hours', str(MAX_HOURS[rung])])
            log(f'waiting for {rung}')
            while True:
                time.sleep(120)
                latest = remote_latest(rung)
                if latest and latest['state'] in ('complete', 'time_slice', 'stopped'):
                    break
            log(f'{rung} finished: state {latest["state"]}, best {latest["best"]}')
        run([PY, '-m', 'modal', 'run', 'modal_runs/app.py::download', '--run', rung])
        best = latest['best']
        if best is None or best['wer'] > STOP_IF_WORSE_THAN:
            log(f'stopping the chain: {rung} best WER {best and best["wer"]} is above {STOP_IF_WORSE_THAN}')
            return
    log('ladder finished')


if __name__ == '__main__':
    main()
