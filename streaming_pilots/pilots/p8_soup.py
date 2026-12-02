"""P8: weight averaging ("model soup") of recipe-v3 arms, scored on Dev-1000 (greedy).

All arms start from the same v2 model, so their weights can be averaged. Each soup is scored at
the --eval-grid on both heads; the best soup is uploaded to the private HF model repo only if
its RNN-T WER at --select-context beats --baseline-wer (the best single arm).

    sbatch slurm/pilot.sbatch p8_soup --arms 81512,81513,81204,81205 \
        --soups "all=81512+81513+81204+81205;rebal=81513+81204;nospeed=81512+81513" --baseline-wer 11.85
"""
import argparse
import json
import os
from pathlib import Path

import torch

from pilots.p0_context_sweep import read_rows
from pilots.p1_adapt import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', required=True, help='comma-separated job ids; model at results/p1_<id>/model.nemo on HF')
    p.add_argument('--soups', required=True, help='"name=id+id;name=id+id+id"')
    p.add_argument('--dev-manifest', default='dev1000.jsonl')
    p.add_argument('--eval-grid', default='70:1,6')
    p.add_argument('--heads', default='rnnt,ctc')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--select-context', default='70,6')
    p.add_argument('--baseline-wer', type=float, default=0.0)
    p.add_argument('--out', default=os.path.join('results', 'p8_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel
    from pilots import hf_store

    root = Path(os.environ.get('DATA_ROOT', 'data'))
    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get('TMPDIR') or '/tmp') / f"soup_{os.environ.get('SLURM_JOB_ID', 'local')}"
    for d in ('/ssd_scratch', '/scratch'):
        if os.access(d, os.W_OK):
            scratch = Path(d) / os.environ.get('USER', 'u') / scratch.name
            break
    scratch.mkdir(parents=True, exist_ok=True)

    states, template = {}, None
    for arm in args.arms.split(','):
        local = scratch / f'{arm}.nemo'
        if not hf_store.download(f'results/p1_{arm}/model.nemo', str(local)):
            raise SystemExit(f'results/p1_{arm}/model.nemo not on HF')
        m = ASRModel.restore_from(str(local), map_location='cpu')
        states[arm] = {k: v.clone() for k, v in m.state_dict().items()}
        if template is None:
            template, template_path = m, local
        else:
            del m
        print(json.dumps({'loaded': arm}), flush=True)

    rows = read_rows(root / args.dev_manifest, 0)
    rows.sort(key=lambda r: -r['duration'])
    paths = [str(root / r['audio_filepath']) for r in rows]
    model = template.cuda().eval()
    model.preprocessor.featurizer.pad_to = 0
    model.preprocessor.featurizer.dither = 0.0
    ref = {k: v for k, v in model.state_dict().items()}
    left, right = (int(x) for x in args.select_context.split(','))
    summary = {'arms': args.arms, 'results': []}
    best = None
    for spec in args.soups.split(';'):
        name, members = spec.split('=')
        members = members.split('+')
        avg = {}
        for k, v in states[members[0]].items():
            if v.is_floating_point():
                avg[k] = sum(states[a][k].double() for a in members) / len(members)
                avg[k] = avg[k].to(ref[k].dtype)
            else:
                avg[k] = v
        model.load_state_dict(avg)
        model.eval()
        recs = evaluate(model, rows, paths, args.heads.split(','), args.eval_grid, args.batch_size, out, f'soup_{name}')
        summary['results'] += recs
        sel = [r for r in recs if r['head'] == 'rnnt' and r['left_frames'] == left and r['right_frames'] == right]
        if sel and (best is None or sel[0]['wer'] < best[1]):
            best = (name, sel[0]['wer'], members)
    summary['best'] = best
    if best and best[1] < args.baseline_wer:
        name, wer, members = best
        avg = {k: ((sum(states[a][k].double() for a in members) / len(members)).to(ref[k].dtype)
                   if v.is_floating_point() else v) for k, v in states[members[0]].items()}
        model.load_state_dict(avg)
        path = scratch / f'soup_{name}.nemo'
        model.save_to(str(path))
        repo_path = f"results/p8_{os.environ.get('SLURM_JOB_ID', 'local')}/soup_{name}.nemo"
        summary['hf_model_upload'] = hf_store.upload(str(path), repo_path)
        summary['hf_path'] = repo_path
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({'best': best, 'uploaded': summary.get('hf_path')}), flush=True)


if __name__ == '__main__':
    import sys
    try:
        main()
        code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int) and e.code:
            print(e.code, flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
