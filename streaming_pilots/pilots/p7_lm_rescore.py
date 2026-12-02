"""P7: how much does a language model built from Train transcripts help?

54% of Dev-1000 utterances (31% of words) are sentences that occur verbatim in Train
(commands like "hey google" and read prompts). This measures the gain from using that text:

  1. RNN-T beam search (N-best) on the adapted streaming model, offline masked at one context
     (P6: equals true streaming once the model is in eval mode).
  2. A word 4-gram, interpolated Kneser-Ney, trained on normalized Train transcripts.
  3. Rescore: am_score + alpha * lm_logprob + beta * n_words + gamma * [hyp is a Train sentence].
     alpha / beta / gamma are grid-searched on Dev-1000 rows 0-499 and reported on rows 500-999.

Also reports greedy WER, beam WER, and the N-best oracle (the headroom any rescoring can reach).
The final transcript in Track 2 is produced at input_finished(), so N-best rescoring of the
final hypothesis is compatible with streaming partials.
"""
import argparse
import collections
import itertools
import json
import math
import os
from pathlib import Path

import torch
from omegaconf import open_dict

from pilots.p0_context_sweep import as_texts, read_rows
from pilots.p2_eval_sets import MODEL
from pilots.scoring import score
from sapc_text.text import normalize_hypothesis


class KneserNey:
    """Interpolated Kneser-Ney word n-gram with a single absolute discount per order."""

    def __init__(self, sentences, order=4, discount=0.75):
        self.n, self.d = order, discount
        self.counts = [collections.Counter() for _ in range(order + 1)]  # counts[k][ngram of length k]
        self.cont = [collections.Counter() for _ in range(order + 1)]    # continuation counts
        for s in sentences:
            w = ['<s>'] * (order - 1) + s.split() + ['</s>']
            for k in range(1, order + 1):
                for i in range(len(w) - k + 1):
                    self.counts[k][tuple(w[i:i + k])] += 1
        for k in range(2, order + 1):
            for g in self.counts[k]:
                self.cont[k - 1][g[1:]] += 1
        self.ctx_total = [collections.Counter() for _ in range(order + 1)]
        self.ctx_types = [collections.Counter() for _ in range(order + 1)]
        for k in range(1, order + 1):
            src = self.counts[k] if k == order else self.cont[k]
            for g, c in src.items():
                self.ctx_total[k][g[:-1]] += c
                self.ctx_types[k][g[:-1]] += 1
        self.vocab = len(self.counts[1]) + 1
        self.cache = {}

    def prob(self, ctx, w):
        key = (ctx, w)
        if key in self.cache:
            return self.cache[key]
        k = len(ctx) + 1
        if k == 1:
            total = self.ctx_total[1][()]
            p_lower = 1.0 / self.vocab
            c = self.cont[1][(w,)]
            p = (max(c - self.d, 0) + self.d * self.ctx_types[1][()] * p_lower) / total
        else:
            lower = self.prob(ctx[1:], w)
            src = self.counts[k] if k == self.n else self.cont[k]
            total = self.ctx_total[k][ctx]
            if total == 0:
                p = lower
            else:
                c = src[ctx + (w,)]
                p = (max(c - self.d, 0) + self.d * self.ctx_types[k][ctx] * lower) / total
        self.cache[key] = p
        return p

    def logprob(self, sentence):
        w = ['<s>'] * (self.n - 1) + sentence.split() + ['</s>']
        return sum(math.log(max(self.prob(tuple(w[i - self.n + 1:i]), w[i]), 1e-12)) for i in range(self.n - 1, len(w)))


def nbest_texts(hyps):
    """NeMo returns NBestHypotheses (beam, return_best_hypothesis=False) or plain Hypothesis."""
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    out = []
    for h in hyps:
        # transcribe(return_hypotheses=True) with return_best_hypothesis=False gives, per file,
        # a plain list of Hypothesis (NeMo 3.0) or an NBestHypotheses (older versions).
        if isinstance(h, (list, tuple)):
            items = list(h)
        else:
            items = getattr(h, 'n_best_hypotheses', None) or [h]
        items = sorted(items, key=lambda it: -float(it.score))
        out.append([(it.text if isinstance(it.text, str) else '', float(it.score)) for it in items])
    return out


def wer_of(rows, hyps):
    return round(score(rows, hyps)[0]['wer'], 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--lm-text', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'train_all_flac.jsonl'))
    p.add_argument('--context', default='70,1')
    p.add_argument('--beam', type=int, default=8)
    p.add_argument('--order', type=int, default=4)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--out', default=os.path.join('results', 'p7_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.manifest, args.limit)
    dev_ids = {r['id'] for r in rows}
    texts = [normalize_hypothesis(r['text']) for r in read_rows(args.lm_text, 0) if r['id'] not in dev_ids]
    lm = KneserNey(texts, order=args.order)
    train_sents = set(texts)
    print(json.dumps({'lm_sentences': len(texts), 'unique': len(train_sents), 'vocab': lm.vocab}), flush=True)

    model = (ASRModel.restore_from(args.model) if args.model.endswith('.nemo')
             else ASRModel.from_pretrained(args.model)).eval().cuda()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    left, right = (int(x) for x in args.context.split(','))
    model.encoder.set_default_att_context_size([left, right])
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]

    model.change_decoding_strategy(decoder_type='rnnt', verbose=False)
    with torch.inference_mode():
        greedy = as_texts(model.transcribe(paths, batch_size=args.batch_size, verbose=False))
    cfg = model.cfg.decoding
    with open_dict(cfg):
        cfg.strategy = 'beam'
        cfg.beam.beam_size = args.beam
        cfg.beam.return_best_hypothesis = False
    model.change_decoding_strategy(decoding_cfg=cfg, decoder_type='rnnt', verbose=False)
    with torch.inference_mode():
        nb = nbest_texts(model.transcribe(paths, batch_size=args.batch_size, verbose=False, return_hypotheses=True))
    model.eval()

    nb = [[(normalize_hypothesis(t), s) for t, s in cand] or [('', 0.0)] for cand in nb]
    feats = [[(t, s, lm.logprob(t), len(t.split()), float(t in train_sents)) for t, s in cand] for cand in nb]

    def pick(alpha, beta, gamma, idx):
        return [max(feats[i], key=lambda f: f[1] + alpha * f[2] + beta * f[3] + gamma * f[4])[0] for i in idx]

    tune, test = range(0, len(rows) // 2), range(len(rows) // 2, len(rows))
    sub = lambda idx: [rows[i] for i in idx]  # noqa: E731
    grid = list(itertools.product([0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], [-1.0, 0, 0.5, 1.0, 2.0], [0, 1.0, 3.0]))
    best = min(grid, key=lambda g: wer_of(sub(tune), pick(*g, tune)))
    # Oracle: the candidate with the fewest word errors, per utterance.
    oracle = []
    for i, cand in enumerate(nb):
        _, per = score([rows[i]] * len(cand), [t for t, _ in cand])
        oracle.append(cand[min(range(len(cand)), key=lambda j: per[j]['word_errors'])][0])

    beam_top = [cand[0][0] for cand in nb]
    summary = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
               'best_alpha_beta_gamma_on_tune': best,
               'all_rows': {'greedy': wer_of(rows, greedy), 'beam': wer_of(rows, beam_top),
                            'rescored': wer_of(rows, pick(*best, range(len(rows)))), 'nbest_oracle': wer_of(rows, oracle)},
               'test_half': {'greedy': wer_of(sub(test), [greedy[i] for i in test]),
                             'beam': wer_of(sub(test), [beam_top[i] for i in test]),
                             'rescored': wer_of(sub(test), pick(*best, test)),
                             'lm_only_alpha_no_sentence_bonus': wer_of(sub(test), pick(best[0], best[1], 0.0, test)),
                             'nbest_oracle': wer_of(sub(test), [oracle[i] for i in test])},
               'mean_nbest_size': round(sum(len(c) for c in nb) / len(nb), 2)}
    print(json.dumps(summary, indent=1), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('P7_DONE', flush=True)


if __name__ == '__main__':
    main()
