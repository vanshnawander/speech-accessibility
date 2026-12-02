"""P8b: greedy model soup (Wortsman et al., 2022) over fine-tuned runs that share an initialisation.

Model merging across fine-tuning trajectories gave a 12% relative WER reduction for Whisper on SAP
(Ducorroy & Riad, Interspeech 2025); our earlier uniform soup of 4 v3 arms (P8) did not help, but it
mixed only 4 models. Here all candidates descend from 90503, so they lie in one basin.

Selection is done on one half of Dev-1000 (speakers split by hash) and the soup is reported on the
other half, so the choice does not overfit the numbers it is judged on (the desktop then scores it on
the full Dev). Steps:
  1. score every candidate alone (RNN-T greedy, --select-context) on the selection half;
  2. sort by WER, start the soup with the best model, add each next model if the soup's WER on the
     selection half does not get worse (greedy soup);
  3. score the final soup and the best single model on both halves and all of Dev-1000 at every
     --eval-grid context; save the soup (model file only) to the public HF model repo.

    sbatch slurm/pilot.sbatch p8b_greedy_soup --candidates 92970,92971,95901,...
"""
import argparse
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import torch

from pilots.p0_context_sweep import read_rows
from pilots.p1_adapt import evaluate


def state_of(path):
    with tarfile.open(path) as tf:
        m = next(x for x in tf.getmembers() if x.name.endswith('model_weights.ckpt'))
        return torch.load(io.BytesIO(tf.extractfile(m).read()), map_location='cpu')


def fetch(job, root):
    """Local results/p1_<job>/model.nemo if present, else the HF model repos."""
    local = Path('results') / f'p1_{job}' / 'model.nemo'
    if local.exists():
        return str(local)
    from pilots import hf_store
    dest = root / f'soup_{job}.nemo'
    if hf_store.download(f'results/p1_{job}/model.nemo', str(dest)):
        return str(dest)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidates', required=True, help='comma-separated p1 job ids sharing an initialisation')
    p.add_argument('--dev-manifest', default='dev1000.jsonl')
    p.add_argument('--select-context', default='70,6')
    p.add_argument('--eval-grid', default='70:1,6')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--save', choices=('greedy', 'uniform'), default='greedy',
                   help='which soup to save as model.nemo; uniform (all candidates) beat greedy on the held-out half '
                        'for the delay-penalised runs (c4: 10.55 vs 11.09 at 160 ms), since greedy selection on '
                        '~500 utterances is noisy')
    p.add_argument('--out', default=os.path.join('results', 'p8b_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    from nemo.collections.asr.models import ASRModel
    out = Path(a.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    data = Path(os.environ.get('DATA_ROOT', 'data'))
    user = os.environ.get('USER', 'user')
    scratch = Path(next((f'{d}/{user}/soup_{os.environ.get("SLURM_JOB_ID", "local")}' for d in ('/ssd_scratch', '/scratch')
                         if os.access(d, os.W_OK)),
                   # private subdirectory: the final rmtree must never remove $TMPDIR itself
                   f"{os.environ.get('TMPDIR') or '/tmp'}/soup_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"))
    scratch.mkdir(parents=True, exist_ok=True)
    rows = read_rows(data / a.dev_manifest, 0)
    half = lambda r: int(hashlib.sha256(r['speaker'].encode()).hexdigest(), 16) % 2  # noqa: E731
    sel = [r for r in rows if half(r) == 0]
    rep = [r for r in rows if half(r) == 1]
    paths = lambda rs: [str(data / r['audio_filepath']) for r in rs]  # noqa: E731
    left, right = (int(x) for x in a.select_context.split(','))
    sel_grid = f'{left}:{right}'

    jobs = [j.strip() for j in a.candidates.split(',') if j.strip()]
    files = {j: fetch(j, scratch) for j in jobs}
    files = {j: f for j, f in files.items() if f}
    print(json.dumps({'candidates': list(files)}), flush=True)
    base_job = next(iter(files))
    model = ASRModel.restore_from(files[base_job], map_location='cpu').cuda().eval()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    keys = set(model.state_dict().keys())
    from pilots.p1_adapt import safe_decoding
    safe_decoding(model)
    states = {}
    for j, f in files.items():
        s = state_of(f)
        if set(s.keys()) != keys:
            print(json.dumps({'skip_incompatible': j, 'missing': len(keys - set(s)), 'extra': len(set(s) - keys)}), flush=True)
            continue
        states[j] = s

    def load(sd):
        model.load_state_dict(sd, strict=True)
        model.eval()

    def wer(rs, tag, grid=sel_grid):
        res = evaluate(model, rs, paths(rs), ['rnnt'], grid, a.batch_size, out, tag)
        return res

    def avg(js):
        sd = {}
        for k in keys:
            t0 = states[js[0]][k]
            if t0.is_floating_point():
                sd[k] = sum(states[j][k].float() for j in js) / len(js)
                sd[k] = sd[k].to(t0.dtype)
            else:
                sd[k] = t0
        return sd

    single = {}
    for j in states:
        load(states[j])
        single[j] = wer(sel, f'single_{j}')[0]['wer']
    order = sorted(single, key=single.get)
    print(json.dumps({'single_selection_half': {j: single[j] for j in order}}), flush=True)
    soup, best = [order[0]], single[order[0]]
    trace = [{'add': order[0], 'wer': best, 'kept': True}]
    for j in order[1:]:
        load(avg(soup + [j]))
        w = wer(sel, f'try_{len(soup) + 1}_{j}')[0]['wer']
        kept = w <= best
        trace.append({'add': j, 'wer': w, 'kept': kept})
        print(json.dumps(trace[-1]), flush=True)
        if kept:
            soup, best = soup + [j], w
    uniform = list(states)
    results = []
    for name, js in (('greedy_soup', soup), ('uniform_soup', uniform), (f'best_single_{order[0]}', [order[0]])):
        load(avg(js))
        for split, rs in (('select_half', sel), ('report_half', rep), ('dev1000', rows)):
            for r in wer(rs, f'{name}_{split}', a.eval_grid):
                results.append({'model': name, 'members': js, 'split': split, **r})
    saved = soup if a.save == 'greedy' else uniform
    (out / 'summary.json').write_text(json.dumps({'args': vars(a), 'single_selection_half': single, 'trace': trace,
                                                  'greedy_members': soup, 'saved_members': saved,
                                                  'saved_model': f'{a.save}_soup', 'results': results}, indent=1))
    load(avg(saved))
    path = scratch / 'greedy_soup.nemo'
    model.save_to(str(path))
    try:
        from pilots import hf_store
        ok = hf_store.upload(path, f'{out}/model.nemo')
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(json.dumps({'hf_error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
    print(json.dumps({'soup_uploaded': ok, 'saved': a.save, 'members': saved}), flush=True)
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    print('P8B_DONE', flush=True)


if __name__ == '__main__':
    main()
