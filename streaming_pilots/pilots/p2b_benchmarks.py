"""Standard ASR benchmarks for every model: where does the dysarthric-speech model stand on
typical speech?

Sets: LibriSpeech test-clean / test-other (data/, already on Ada) and the Open ASR Leaderboard test
sets from the ungated mirror hf-audio/esb-datasets-test-only-sorted: AMI (IHM), Earnings-22,
GigaSpeech, SPGISpeech, VoxPopuli, Common Voice. TED-LIUM is not in the mirror (its only source is a
~50 GB archive) and is left out.

The ESB audio (~20 GB parquet) is converted on node-local scratch, never on the /home2 quota, and
deleted at the end. Each model is decoded with pilots.p2_eval_sets (greedy RNN-T, given streaming
context), then rescored with the Whisper English normalizer used by the Open ASR Leaderboard, so the
numbers are comparable with published ones. The SAPC normalisation (p2's own score) is kept too.

Usage: p2b_benchmarks --models "name=spec;name=spec" [--contexts 70,6] [--sets ...]
  spec: an NGC/HF model id, hf:<path in the private repo>, best:<job ids>, or mamba:hf:<path>.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ESB_SETS = ('ami', 'earnings22', 'gigaspeech', 'spgispeech', 'voxpopuli', 'common_voice')
ESB_REPO = 'hf-audio/esb-datasets-test-only-sorted'


def log(**kw):
    print(json.dumps(kw), flush=True)


def prepare_esb(root, configs):
    """Convert each ESB test config to 16 kHz FLAC + manifest under root (node-local)."""
    from pilots import fetch_external
    fetch_external.ESB_REPO = ESB_REPO
    for c in configs:
        man = root / f'esb_{c}_test.jsonl'
        if man.exists():
            continue
        t0 = time.time()
        fetch_external.esb(root, (c,))
        n = sum(1 for _ in man.open()) if man.exists() else 0
        log(event='esb_ready', set=c, rows=n, minutes=round((time.time() - t0) / 60, 1))


def _ed(a, b):
    try:
        import editdistance
        return editdistance.eval(a, b)
    except ImportError:
        d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(b) + 1):
                cur = d[j]
                d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
                prev = cur
        return d[len(b)]


def wer_counts(ref, hyp):
    r = ref.split()
    return _ed(r, hyp.split()), len(r)


def cer_counts(ref, hyp):
    r = ' '.join(ref.split())
    return _ed(r, ' '.join(hyp.split())), len(r)


def whisper_score(manifest, predictions, norm):
    refs = {}
    for line in open(manifest, encoding='utf-8'):
        r = json.loads(line)
        refs[r['id']] = r['text']
    e = n = ce = cn = 0
    with open(predictions, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            ref, hyp = norm(refs[row['id']]), norm(row['raw_hypos'] or '')
            if not ref.strip():
                continue
            a, b = wer_counts(ref, hyp)
            c, d = cer_counts(ref, hyp)
            e, n, ce, cn = e + a, n + b, ce + c, cn + d
    return {'wer': round(100 * e / max(n, 1), 2), 'cer': round(100 * ce / max(cn, 1), 2), 'ref_words': n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', required=True, help='"name=spec;name=spec"')
    p.add_argument('--sets', default='libri_test_clean,libri_test_other,' + ','.join(ESB_SETS))
    p.add_argument('--contexts', default='70,6')
    p.add_argument('--batch-seconds', type=float, default=300)
    p.add_argument('--scratch', default='')
    p.add_argument('--keep-scratch', action='store_true')
    p.add_argument('--out', default=os.path.join('results', 'p2b_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(os.environ.get('DATA_ROOT', 'data'))
    user = os.environ.get('USER', 'user')
    scratch = Path(a.scratch or next((f'{d}/{user}/bench_{os.environ.get("SLURM_JOB_ID", "local")}'
                                      for d in ('/ssd_scratch', '/scratch') if os.access(d, os.W_OK)), '/tmp/bench'))
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(scratch / 'tmp')
    (scratch / 'tmp').mkdir(exist_ok=True)
    sets = [s for s in a.sets.split(',') if s]
    esb = [s for s in sets if s in ESB_SETS]
    prepare_esb(scratch, esb)
    # p2 takes one audio root: link the LibriSpeech manifests and audio into scratch.
    for s in sets:
        if s.startswith('libri_'):
            src = data / f'{s}.jsonl'
            if src.exists() and not (scratch / src.name).exists():
                shutil.copy2(src, scratch / src.name)
    if (data / 'external').exists() and not (scratch / 'external' / 'LibriSpeech').exists():
        (scratch / 'external').mkdir(exist_ok=True)
        os.symlink((data / 'external' / 'LibriSpeech').resolve(), scratch / 'external' / 'LibriSpeech')
    spec = ','.join(f'{s}={s if s.startswith("libri_") else "esb_" + s + "_test"}.jsonl' for s in sets)
    import json as _j
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    norm = EnglishTextNormalizer(_j.load(open(data / 'whisper_english.json')))
    table = []
    for item in a.models.split(';'):
        if not item.strip():
            continue
        name, mspec = item.split('=', 1)
        mout = out / name
        cmd = [sys.executable, '-m', 'pilots.p2_eval_sets', '--model', mspec, '--tag', name, '--sets', spec,
               '--audio-root', str(scratch), '--limit', '0', '--contexts', a.contexts, '--heads', 'rnnt',
               '--batch-seconds', str(a.batch_seconds), '--out', str(mout)]
        t0 = time.time()
        rc = subprocess.call(cmd, env={**os.environ, 'DATA_ROOT': str(scratch)})
        log(event='model_done', model=name, rc=rc, minutes=round((time.time() - t0) / 60, 1))
        if not (mout / 'summary.json').exists():
            continue
        for r in json.load(open(mout / 'summary.json'))['results']:
            pred = mout / 'configs' / f"{name}_{r['set']}_{r['head']}_L{r['left_frames']}_R{r['right_frames']}.predictions.csv"
            man = scratch / (r['set'] + '.jsonl' if r['set'].startswith('libri_') else f"esb_{r['set']}_test.jsonl")
            ws = whisper_score(man, pred, norm)
            rec = {'model': name, 'set': r['set'], 'chunk_ms': r['chunk_ms'], 'rows': r['rows'], 'hours': r['hours'],
                   'wer_whisper_norm': ws['wer'], 'cer_whisper_norm': ws['cer'],
                   'wer_sapc_norm': r['wer'], 'cer_sapc_norm': r.get('cer'), 'seconds': r['seconds']}
            table.append(rec)
            log(**rec)
            (out / 'summary.json').write_text(json.dumps({'args': vars(a), 'results': table}, indent=1))
    if not a.keep_scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    print('P2B_DONE', flush=True)


if __name__ == '__main__':
    main()
