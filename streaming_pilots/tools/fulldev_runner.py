"""Evaluation runner for the leaderboard (desktop CPU, one job per invocation, CPU-moderated).

Both targets must hold at the deployed setting, and the 0.7 s latency target needs 160 ms chunks, so
KEY models (soups, delay-penalised runs, runs started from a soup) get full Dev at 560 AND 160 ms and
are evaluated first; every model gets the Track 2 latency test at 560 and 160 ms.
Order of work: latency of KEY models, full Dev of KEY models (560, then 160 ms), other full Dev,
other latency. Within KEY, soups and delay-penalised models go first. A run counts as started from a soup
if its queued --base-model (args.base_model_spec, or the mirrored queue file) names a p8b_ soup.

Earlier description:

  1. full Dev (47,929 utterances, greedy RNN-T, 560 ms; 8 threads, nice 19) for every finished run
     with a model in the public HF model repo and no full-Dev result yet, best Dev-1000 first;
  2. Track 2 latency (competition Docker image + official harness, 4 CPUs, real-time 100 ms pieces,
     114-utterance streaming subset) + latency anatomy, for every model that has a full-Dev result
     and a local model file but no latency result yet.
Latency jobs go first (15 min each), so the leaderboard's latency column fills quickly.

Results: results/fulldev_<job>/summary.json, results/track2_latency_<job>/latency.summary.json,
results/study/latency_anatomy_<job>.json. Models: models/fd/ (model files only).

    python tools/fulldev_runner.py [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SP = Path(__file__).resolve().parents[1]
MIRROR = SP / 'ada_mirror' / 'results'
PUBLIC = 'vanshnawander/sapc2-streaming-asr-models'
SAPC = Path.home() / 'Documents' / 'speech-accessibility' / 'SAPC'
ROOT = Path.home() / 'Documents' / 'speech-accessibility' / 'external_data' / 'sapc_dataroot'
DEV_AUDIO = Path('/media/vansh-nawander/c0feb600-2305-4998-9282-7e8c769cb5eb/speech-accessibility/dev')
VENV = Path.home() / 'Documents' / 'speech-accessibility' / 'external_data' / 'sapc_nemo_venv'
TEMPLATE = Path.home() / 'Documents' / 'speech-accessibility' / 'SAPC-template'
KNOWN = {'81513': 'fulldev_v3b', '90503': 'fulldev_90503', '92970': 'fulldev_92970'}
KNOWN_LAT = {'90503': 'track2_latency_90503'}
LOCAL = {'90503': SP / 'models/v4_90503/p1_90503.nemo', '92970': SP / 'models/v5_92970/results/p1_92970/model.nemo'}


def done_jobs():
    """Models with a full-Dev result at 560 ms (dirs fulldev_<job>; 160 ms results live in fulldev_<job>_r1)."""
    out = {}
    for d in (SP / 'results').glob('fulldev_*'):
        if (d / 'summary.json').exists() and not d.name.endswith(('_r1', '_r0')):
            out[d.name[len('fulldev_'):]] = d.name
    for job, name in KNOWN.items():
        if (SP / 'results' / name / 'summary.json').exists():
            out[job] = name
    return out


def trained80(run):
    """True for models trained with 80 ms chunks (right context 0), e.g. a48: evaluate them at 80 ms too.
    A soup counts when any member was (its members' args are not in the soup's own args)."""
    a = run.get('args', {}) or {}
    ctx = str(a.get('train_contexts') or '')
    if '70,0' in ctx.replace(' ', ''):
        return True
    members = run.get('saved_members') or run.get('members') or []
    return any(trained80(_RUNS.get(str(m), {})) for m in members) if _RUNS else False


_RUNS = {}


def latency_dir(job, right=6):
    name = KNOWN_LAT.get(job, f'track2_latency_{job}')
    return SP / 'results' / (name + {1: '_r1', 0: '_r0'}.get(right, ''))


def latency_done(job, right=6):
    return (latency_dir(job, right) / 'latency.summary.json').exists()


def fulldev160_done(job):
    if (SP / 'results' / f'fulldev_{job}_r1' / 'summary.json').exists():
        return True
    s = SP / 'results' / KNOWN.get(job, f'fulldev_{job}') / 'summary.json'
    try:
        return any(r.get('right_frames') == 1 for r in json.loads(s.read_text()).get('results', []))
    except Exception:  # noqa: BLE001
        return False


def queued_base_specs():
    """run_dir -> --base-model as queued, from the mirrored queue files (runs before base_model_spec was recorded)."""
    out = {}
    for f in (SP / 'ada_mirror' / 'queue').glob('**/*.args'):
        lines = [x.strip() for x in f.read_text().splitlines()]
        get = lambda k: lines[lines.index(k) + 1] if k in lines and lines.index(k) + 1 < len(lines) else None  # noqa: E731
        if get('--run-dir'):
            out[get('--run-dir')] = get('--base-model') or ''
    return out


_SPECS = None


def base_spec(d):
    global _SPECS
    a = (d or {}).get('args', {})
    if a.get('base_model_spec'):
        return a['base_model_spec']
    if _SPECS is None:
        _SPECS = queued_base_specs()
    return _SPECS.get(a.get('run_dir') or '', str(a.get('base_model', '')))


def is_key(job, d):
    """Soups, delay-penalised runs and runs started from a soup: evaluated first, at 560 and 160 ms."""
    a = (d or {}).get('args', {})
    return job.startswith('p8b_') or float(a.get('delay_penalty') or 0) > 0 or 'p8b_' in base_spec(d)


def local_model(job):
    for p in (LOCAL.get(job), SP / 'models' / 'fd' / model_repo_path(job)):
        if p and Path(p).exists():
            return Path(p)
    return None


def finished_runs():
    """Training runs (p1_<job>, keyed by job id) and model soups (p8b_<job>, keyed 'p8b_<job>')."""
    runs = {}
    for s in MIRROR.glob('p1_*/summary.json'):
        try:
            d = json.loads(s.read_text())
        except Exception:  # noqa: BLE001
            continue
        if d.get('finished') and d.get('saved_weights'):
            runs[s.parent.name[3:]] = d
    seen = set()
    # oldest first (numeric job id: as text 'p8b_100606' < 'p8b_99963'); a later soup with the same members is a duplicate
    for s in sorted(MIRROR.glob('p8b_*/summary.json'), key=lambda s: int(s.parent.name.split('_')[1]) if s.parent.name.split('_')[1].isdigit() else 0):
        try:
            d = json.loads(s.read_text())
        except Exception:  # noqa: BLE001
            continue
        members = d.get('saved_members') or d.get('greedy_members') or []
        key = tuple(sorted(members))
        if key and key in seen:
            continue   # identical weights to an earlier soup: nothing new to evaluate
        seen.add(key)
        if members:
            dev = [r for r in d.get('results', []) if r.get('model') == d.get('saved_model', 'greedy_soup') and r.get('split') == 'dev1000']
            d['results'] = [{**r, 'tag': 'after'} for r in dev]
            d['saved_weights'] = 'raw'
            runs[s.parent.name] = d
    return runs


def model_repo_path(job):
    return f'results/{job}/model.nemo' if job.startswith('p8b_') else f'results/p1_{job}/model.nemo'


def dev1000(d):
    tag = 'ema' if d.get('saved_weights') == 'ema' else 'after'
    return min((r['wer'] for r in d.get('results', []) if r.get('tag') == tag and r.get('head') == 'rnnt'
                and r.get('right_frames') == 6), default=99.0)


def run_latency(job, model, mamba, right=6):
    out = latency_dir(job, right)
    out.mkdir(parents=True, exist_ok=True)
    mp = str(model.resolve())
    cmd = ['docker', 'run', '--rm', '--cpus=4', '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp',
           '-e', 'SAPC_NEMO_THREADS=4', '-e', f'SAPC_NEMO_MODEL={mp}', '-e', f'SAPC_NEMO_MAMBA={1 if mamba else 0}',
           '-e', f'SAPC_NEMO_RIGHT={right}',
           '-v', '/etc/passwd:/etc/passwd:ro', '-v', '/etc/group:/etc/group:ro',
           '-v', f'{SP}:/work/sp', '-v', f'{TEMPLATE}:/work/tpl:ro', '-v', f'{VENV}:/opt/sapc_nemo',
           '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{DEV_AUDIO}:{DEV_AUDIO}:ro', '-v', f'{Path(mp).parent}:{Path(mp).parent}:ro',
           '-v', f'{out}:/out', 'xiuwenz2/sapc2-runtime:latest', 'python3', '/work/tpl/track2_starting_kit/local_decode.py',
           '--submission-dir', '/work/sp/submission/nemo_track2', '--manifest-csv', f'{ROOT}/manifest/Dev_streaming.csv',
           '--streaming-manifest-csv', f'{ROOT}/manifest/Dev_streaming.csv', '--data-root', str(ROOT),
           '--out-csv', '/out/Dev_streaming.predict.csv', '--out-partial-json', '/out/Dev_streaming.partial_results.json']
    with (out / 'run.log').open('w') as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if rc == 0:
        subprocess.call(['bash', str(TEMPLATE / 'steps/eval/evaluate_latency.sh'), '--partial-json',
                         str(out / 'Dev_streaming.partial_results.json'), '--manifest-csv', f'{ROOT}/manifest/Dev_streaming.csv',
                         '--out-json', str(out / 'latency.summary.json')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (SP / 'results' / 'study').mkdir(exist_ok=True)
        chunks = {1: ('9', '16'), 0: ('1', '8')}.get(right, ('49', '56'))
        subprocess.call([sys.executable, str(SP / 'tools/latency_anatomy.py'), str(out), *chunks,
                         str(SP / 'results' / 'study' / f'latency_anatomy_{job}{ {1: "_r1", 0: "_r0"}.get(right, "") }.json')],
                        stdout=subprocess.DEVNULL)
    return rc


def main():
    """Run evaluation jobs back to back until none is left (the CPU is not left idle between the site
    loop's 20-minute checks); --max-jobs bounds one invocation so new results reach the site regularly."""
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--max-jobs', type=int, default=6)
    a = p.parse_args()
    # The Dev audio lives on a data partition that is not remounted after a reboot. Without it every Dev
    # symlink is dangling, and `docker -v` would create the missing mount point as root-owned empty
    # directories (which then push the real mount to "<uuid>1" and keep it broken). So stop here instead.
    if not (DEV_AUDIO.is_dir() and any(DEV_AUDIO.iterdir())):
        print(json.dumps({'error': f'Dev audio missing at {DEV_AUDIO}: mount the data partition '
                                   f'(udisksctl mount -b /dev/nvme0n1p5); no evaluation started'}), flush=True)
        return
    for _ in range(1 if a.dry_run else a.max_jobs):
        global _SPECS
        _SPECS = None  # re-read the mirrored queue files each job
        if not step(a.dry_run):
            break


def step(dry_run):
    """Do the next evaluation job; False when there is nothing to do."""
    from huggingface_hub import HfApi
    files = set(HfApi().list_repo_files(PUBLIC, repo_type='model'))
    runs = finished_runs()
    _RUNS.clear()
    _RUNS.update(runs)
    done = done_jobs()
    key = {j for j, d in runs.items() if is_key(j, d)}
    frontier = {j for j in key if j.startswith('p8b_') or float(runs[j].get('args', {}).get('delay_penalty') or 0) > 0}
    # KEY first; within KEY, soups and delay-penalised models (the accuracy/latency frontier) first; then by Dev-1000
    # soups before single runs: a soup is the candidate model, its members are only ingredients
    # results/fulldev_priority.txt (one job id per line, '#' comments) jumps ahead of everything else, in file order
    pf = SP / 'results' / 'fulldev_priority.txt'
    prio = [ln.split('#')[0].strip() for ln in pf.read_text().splitlines()] if pf.exists() else []
    prio = [j for j in prio if j]
    prank = lambda j: prio.index(j) if j in prio else len(prio)  # noqa: E731
    order = lambda js: sorted(js, key=lambda j: (prank(j), j not in key, j not in frontier, not j.startswith('p8b_'), dev1000(runs.get(j, {}))))  # noqa: E731
    evaluable = lambda j: j.isdigit() or j.startswith('p8b_')  # noqa: E731
    todo = [j for j in order(runs) if j not in done and model_repo_path(j) in files]
    todo160 = [j for j in order(key) if j in done and not fulldev160_done(j)]
    # 80 ms chunks (right context 0) only for models trained with them (a48 family: --train-contexts has 70,0)
    lat_todo = [(j, r) for j in order(done) if evaluable(j) and local_model(j)
                for r in ((6, 1, 0) if trained80(runs.get(j, {})) else (6, 1)) if not latency_done(j, r)]
    todo80 = [j for j in order(key) if j in done and trained80(runs.get(j, {}))
              and not (SP / 'results' / f'fulldev_{j}_r0' / 'summary.json').exists()]
    lat_key = [x for x in lat_todo if x[0] in key]
    lat_rest = [x for x in lat_todo if x[0] not in key]
    missing = [j for j in runs if j not in done and model_repo_path(j) not in files]
    status = {'key_models': order(key), 'pending': todo, 'pending_160ms': todo160, 'pending_80ms': todo80,
              'latency_pending': [f'{j}@{(r + 1) * 80}ms' for j, r in lat_key + lat_rest],
              'done': sorted(done), 'no_model_file': sorted(missing)}
    (SP / 'results' / 'fulldev_queue.json').write_text(json.dumps(status, indent=1))
    print(json.dumps(status), flush=True)
    if dry_run:
        return False
    mamba = lambda j: bool(runs.get(j, {}).get('args', {}).get('mamba_mixer'))  # noqa: E731
    if lat_key:
        j, r = lat_key[0]
        rc = run_latency(j, local_model(j), mamba(j), r)
        print(json.dumps({'latency_job': j, 'right': r, 'rc': rc}), flush=True)
        return rc == 0 and latency_done(j, r)   # a failing job must not be retried in a tight loop
    key_todo = [j for j in todo if j in key]
    # A priority model whose 160 ms full Dev is still missing (e.g. its run was cut by a power loss after the
    # 560 ms half, 2026-12-01 c11) finishes before lower-priority models start.
    prio160 = [j for j in todo160 if prank(j) < len(prio)]
    if prio160 and (not key_todo or prank(prio160[0]) <= prank(key_todo[0])):
        return full_dev(prio160[0], runs, '70,1', SP / 'results' / f'fulldev_{prio160[0]}_r1')
    if key_todo:
        return full_dev(key_todo[0], runs, '70,6;70,1', SP / 'results' / f'fulldev_{key_todo[0]}')
    if todo160:
        return full_dev(todo160[0], runs, '70,1', SP / 'results' / f'fulldev_{todo160[0]}_r1')
    if todo80:
        return full_dev(todo80[0], runs, '70,0', SP / 'results' / f'fulldev_{todo80[0]}_r0')
    if todo:
        return full_dev(todo[0], runs, '70,6', SP / 'results' / f'fulldev_{todo[0]}')
    if lat_rest:
        j, r = lat_rest[0]
        rc = run_latency(j, local_model(j), mamba(j), r)
        print(json.dumps({'latency_job': j, 'right': r, 'rc': rc}), flush=True)
        return rc == 0 and latency_done(j, r)
    return False


def full_dev(job, runs, contexts, out):
    d = runs[job]
    local = local_model(job)
    if local is None:
        from huggingface_hub import hf_hub_download
        local = Path(hf_hub_download(PUBLIC, model_repo_path(job), repo_type='model', local_dir=str(SP / 'models' / 'fd')))
    spec = ('mamba:' if d.get('args', {}).get('mamba_mixer') else '') + str(local)
    env = {**os.environ, 'EVAL_THREADS': '8', 'OMP_NUM_THREADS': '8', 'PYTHONPATH': str(SP)}
    cmd = ['nice', '-n', '19', sys.executable, '-m', 'pilots.p2_eval_sets', '--model', spec, '--tag', f'p1_{job}_fulldev',
           '--sets', 'sapc_full_dev=manifests/dev.jsonl', '--audio-root', str(SAPC), '--limit', '0',
           '--contexts', contexts, '--heads', 'rnnt', '--batch-seconds', '120', '--out', str(out)]
    with (SP / 'results' / f'{out.name}.log').open('w') as log:
        rc = subprocess.call(cmd, cwd=SP, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps({'fulldev_job': job, 'contexts': contexts, 'rc': rc}), flush=True)
    return rc == 0 and (out / 'summary.json').exists()


if __name__ == '__main__':
    main()
