"""P1g: audit every training utterance with a trained model, to find examples that hinder learning.

For each utterance of --train-manifest (staged on node-local scratch, like training), records
  - greedy RNN-T hypothesis and word errors (560 ms streaming context),
  - CTC loss per target token (the label-noise signal: a transcript that does not match its audio
    has a high per-token loss even for a good model, whatever the decoder outputs),
  - duration, words, speaker, etiology.
Output: results/p1g_<job>/audit.jsonl (one row per utterance, no audio and no transcript text beyond
the hypothesis needed for analysis; stays on Ada / the desktop, never uploaded).

The analysis (desktop) then flags outliers per etiology and speaker, and a cleaned manifest is built
for a retraining run. Named p1* so slurm/pilot.sbatch stages the training audio.

    sbatch slurm/pilot.sbatch p1g_train_audit --model results/p1_95901/model.nemo
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from pilots.p0_context_sweep import read_rows
from pilots.p2_eval_sets import transcribe_bucketed
from pilots.scoring import score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train-manifest', default='train_v4_flac.jsonl')
    p.add_argument('--max-duration', type=float, default=54.0)
    p.add_argument('--right', type=int, default=6)
    p.add_argument('--batch-seconds', type=float, default=400.0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--out', default=os.path.join('results', 'p1g_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    from nemo.collections.asr.models import ASRModel
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get('DATA_ROOT', 'data'))
    model_path = a.model
    if model_path.startswith('hf:'):
        from pilots import hf_store
        local = Path(os.environ.get('TMPDIR') or '/tmp') / 'audit_model.nemo'
        if not hf_store.download(model_path[3:], str(local)):
            raise SystemExit(f'{model_path} not found')
        model_path = str(local)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ASRModel.restore_from(model_path, map_location='cpu').to(dev).eval()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    model.encoder.set_default_att_context_size([70, a.right])
    from pilots.p1_adapt import safe_decoding
    safe_decoding(model)
    rows = [r for r in read_rows(root / a.train_manifest, a.limit) if 0.5 <= r['duration'] <= a.max_duration]
    for r in rows:
        r.setdefault('refs', [r['text']])
    paths = [str(root / r['audio_filepath']) for r in rows]
    print(json.dumps({'audit_rows': len(rows), 'hours': round(sum(r['duration'] for r in rows) / 3600, 1)}), flush=True)

    # 1) greedy RNN-T hypotheses (resumable cache in the output dir)
    t0 = time.time()
    from omegaconf import open_dict
    import copy
    dcfg = copy.deepcopy(model.cfg.decoding)
    with open_dict(dcfg):
        dcfg.strategy = 'greedy_batch'
        dcfg.greedy.use_cuda_graph_decoder = False
    from pilots.decoding import set_decoding
    set_decoding(model, 'rnnt', dcfg)
    hyps = transcribe_bucketed(model, paths, [r['duration'] for r in rows], a.batch_seconds, out / 'hyps.jsonl')
    metrics, per_row = score(rows, hyps)
    print(json.dumps({'rnnt_done_min': round((time.time() - t0) / 60, 1), **metrics}), flush=True)

    # 2) CTC loss per target token, duration-sorted batches
    model.eval()
    t0 = time.time()
    order = sorted(range(len(rows)), key=lambda i: rows[i]['duration'])
    ctc = [None] * len(rows)
    blank = model.decoding.blank_id if hasattr(model, 'decoding') else None
    vocab = model.tokenizer.vocab_size
    batch, total = [], 0.0

    def run(idx):
        wavs = [sf.read(paths[i], dtype='float32')[0] for i in idx]
        lens = torch.tensor([len(w) for w in wavs])
        sig = torch.zeros(len(wavs), int(lens.max()))
        for k, w in enumerate(wavs):
            sig[k, :len(w)] = torch.from_numpy(np.asarray(w).reshape(-1))
        toks = [model.tokenizer.text_to_ids(rows[i]['refs'][0]) for i in idx]   # normalised reference (training text)
        tl = torch.tensor([len(t) for t in toks])
        tg = torch.tensor([x for t in toks for x in t])
        with torch.inference_mode():
            enc, el = model.forward(input_signal=sig.to(dev), input_signal_length=lens.to(dev))
            lp = model.ctc_decoder(encoder_output=enc).float()               # (B, T, V+1) log-probs
            loss = F.ctc_loss(lp.transpose(0, 1), tg.to(dev), el, tl.to(dev), blank=lp.shape[-1] - 1,
                              reduction='none', zero_infinity=True)
        for k, i in enumerate(idx):
            ctc[i] = round(float(loss[k]) / max(int(tl[k]), 1), 4)

    for i in order:
        if batch and total + rows[i]['duration'] > a.batch_seconds:
            run(batch)
            batch, total = [], 0.0
        batch.append(i)
        total += rows[i]['duration']
    if batch:
        run(batch)
    print(json.dumps({'ctc_done_min': round((time.time() - t0) / 60, 1)}), flush=True)

    with (out / 'audit.jsonl').open('w') as f:
        for r, pr, c in zip(rows, per_row, ctc):
            f.write(json.dumps({'id': r['id'], 'speaker': r.get('speaker'), 'etiology': r.get('etiology'),
                                'duration': r['duration'], 'words': pr['words'], 'word_errors': pr['word_errors'],
                                'hyp': pr['hyp'], 'ctc_per_token': c}) + '\n')
    (out / 'summary.json').write_text(json.dumps({'args': vars(a), 'rows': len(rows), **metrics}, indent=1))
    print('P1G_DONE', flush=True)


if __name__ == '__main__':
    main()
