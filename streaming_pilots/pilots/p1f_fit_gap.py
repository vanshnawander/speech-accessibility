"""P1f: is the etiology gap underfitting or a new-speaker generalization gap?

Scores one model on (a) a sample of utterances from TRAIN speakers it was trained on and (b) the
Dev-1000 subset (speakers never seen), per etiology, with the same greedy streaming setting.

  train WER ~ dev WER, both high  -> the model cannot fit that kind of speech (capacity,
                                     optimization, label noise): train longer / bigger / cleaner.
  train WER << dev WER            -> it fits seen speakers but does not transfer to new ones:
                                     more speakers, speaker-style augmentation, regularization.

The train sample takes --speakers speakers per etiology and --utts utterances from each
(SHA-256 order, deterministic), limited to --max-duration so every clip was really in training.
Named p1* so slurm/pilot.sbatch stages the training audio.

    sbatch slurm/pilot.sbatch p1f_fit_gap --model hf:results/p1_69655/model.nemo
"""
import argparse
import collections
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch

from pilots.p0_context_sweep import read_rows
from pilots.p1_adapt import evaluate, resolve_best


def sample_train(manifest, speakers, utts, max_duration):
    by_et = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in read_rows(manifest, 0):
        if r['duration'] <= max_duration and r.get('etiology'):
            by_et[r['etiology']][r['speaker']].append(r)
    key = lambda s: hashlib.sha256(s.encode()).digest()
    rows = []
    for et in sorted(by_et):
        for spk in sorted(by_et[et], key=key)[:speakers]:
            for r in sorted(by_et[et][spk], key=lambda r: key(r['id']))[:utts]:
                rows.append({**r, 'refs': [r['text']]})
    return rows


def per_speaker(config_file, speaker_of, etiology_of):
    acc = collections.defaultdict(lambda: [0.0, 0.0])
    for line in open(config_file, encoding='utf-8'):
        r = json.loads(line)
        a = acc[speaker_of[r['id']]]
        a[0] += r['word_errors']
        a[1] += r['words']
    by_et = collections.defaultdict(list)
    for spk, (e, n) in acc.items():
        by_et[etiology_of[spk]].append(100 * e / max(n, 1))
    return {et: {'speakers': len(v), 'median': round(statistics.median(v), 2),
                 'p75': round(sorted(v)[int(0.75 * (len(v) - 1))], 2),
                 'over_30pct': sum(x > 30 for x in v)} for et, v in sorted(by_et.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='.nemo path or hf:<path in the private repo>')
    p.add_argument('--train-manifest', default='train_v2_flac.jsonl')
    p.add_argument('--dev-manifest', default='dev1000.jsonl')
    p.add_argument('--speakers', type=int, default=40)
    p.add_argument('--utts', type=int, default=8)
    p.add_argument('--max-duration', type=float, default=20.0)
    p.add_argument('--eval-grid', default='70:1,6')
    p.add_argument('--heads', default='rnnt')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--out', default=os.path.join('results', 'p1f_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    root = Path(os.environ.get('DATA_ROOT', 'data'))
    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    model_path = args.model
    if model_path.startswith('best:'):
        model_path = resolve_best(model_path[5:])
    if model_path.startswith('hf:'):
        from pilots import hf_store
        local = root / 'artifacts' / 'fit_gap.nemo'
        local.parent.mkdir(parents=True, exist_ok=True)
        if not hf_store.download(model_path[3:], str(local)):
            raise SystemExit(f'{model_path} not found in the HF repo')
        model_path = str(local)
    model = ASRModel.restore_from(model_path).cuda().eval()
    model.preprocessor.featurizer.pad_to = 0
    from pilots.p1_adapt import safe_decoding
    safe_decoding(model)

    sets = {'train_seen': sample_train(root / args.train_manifest, args.speakers, args.utts, args.max_duration),
            'dev_unseen': read_rows(root / args.dev_manifest, 0)}
    summary = {'model': args.model, 'sets': {k: len(v) for k, v in sets.items()}, 'results': [], 'per_speaker': {}}
    for name, rows in sets.items():
        # Longest first: an out-of-memory batch shows up immediately, not at the end.
        rows.sort(key=lambda r: -r['duration'])
        paths = [str(root / r['audio_filepath']) for r in rows]
        speaker_of = {r['id']: r['speaker'] for r in rows}
        etiology_of = {r['speaker']: r['etiology'] for r in rows}
        recs = evaluate(model, rows, paths, args.heads.split(','), args.eval_grid, args.batch_size, out, name)
        summary['results'] += recs
        for rec in recs:
            f = out / 'configs' / f"{name}_{rec['head']}_L{rec['left_frames']}_R{rec['right_frames']}.jsonl"
            summary['per_speaker'][f"{name}_{rec['head']}_{rec['chunk_ms']}ms"] = per_speaker(f, speaker_of, etiology_of)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({'done': True, 'out': str(out)}), flush=True)


if __name__ == '__main__':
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
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # NeMo dataloader workers keep the process alive on Ada otherwise
