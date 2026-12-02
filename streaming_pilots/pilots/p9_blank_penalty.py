"""P9: greedy decoding with a blank penalty, against the deletion bias.

Full-Dev error analysis (large 50/50 model, RNN-T 160 ms): deletions are 7.6% of reference
words (Moonshine Tiny RL: 3.0%), 904 empty outputs, truncated transcripts cause 14% of errors.
A transducer that is unsure emits blank. Subtracting a constant from the blank logit before the
greedy argmax (RNN-T joint and CTC log-probs) is a standard, decode-time-only remedy; decoding
stays greedy and streaming.

  python -m pilots.p9_blank_penalty --model M --manifest dev1000.jsonl --audio-root data \
      --penalties 0,0.5,1,1.5,2,3 --context 70,1 --heads rnnt,ctc

Writes <out>/summary.json with WER, CER, deletion/insertion counts and empty outputs per penalty.
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
from omegaconf import open_dict

from pilots.p0_context_sweep import as_texts, read_rows
from pilots.p2_eval_sets import transcribe_bucketed
from pilots.scoring import score
from sapc_text.text import normalize_hypothesis


class BlankPenalty:
    """Subtracts `value` from the blank logit of the RNN-T joint and of the CTC head."""

    def __init__(self, model):
        self.value = 0.0
        joint = model.joint
        self.rnnt_blank = joint.num_classes_with_blank - 1
        orig_joint = joint.joint_after_projection

        def joint_after_projection(f, g):
            out = orig_joint(f, g)
            if self.value:
                out = out.clone()
                out[..., self.rnnt_blank] -= self.value
            return out

        joint.joint_after_projection = joint_after_projection
        ctc = model.ctc_decoder
        self.ctc_blank = ctc.num_classes_with_blank - 1
        orig_ctc = ctc.forward

        def ctc_forward(*args, **kwargs):
            out = orig_ctc(*args, **kwargs)
            if self.value:
                out = out.clone()
                out[..., self.ctc_blank] -= self.value
            return out

        ctc.forward = ctc_forward


def del_ins(rows, hyps):
    """Deletions / insertions as length differences against the shorter-error reference (cheap proxy)."""
    d = i = empty = 0
    for r, h in zip(rows, hyps):
        hw = len(normalize_hypothesis(h or '').split())
        rw = len(r['refs'][0].split())
        d += max(rw - hw, 0)
        i += max(hw - rw, 0)
        empty += hw == 0
    return d, i, empty


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--audio-root', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--penalties', default='0,0.5,1,1.5,2,3')
    p.add_argument('--context', default='70,1')
    p.add_argument('--heads', default='rnnt,ctc')
    p.add_argument('--batch-seconds', type=float, default=200)
    p.add_argument('--out', default=os.path.join('results', 'p9_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    model = ASRModel.restore_from(args.model).eval().cuda()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    left, right = (int(x) for x in args.context.split(','))
    model.encoder.set_default_att_context_size([left, right])
    # CUDA graphs would bake the penalty in at capture time; plain greedy_batch re-reads it.
    cfg = copy.deepcopy(model.cfg.decoding)
    with open_dict(cfg):
        cfg.strategy = 'greedy_batch'
        cfg.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(decoding_cfg=cfg, decoder_type='rnnt', verbose=False)
    bp = BlankPenalty(model)
    rows = read_rows(args.manifest, args.limit)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]
    durs = [r['duration'] for r in rows]
    results = []
    for head in args.heads.split(','):
        if head == 'rnnt':
            model.change_decoding_strategy(decoding_cfg=cfg, decoder_type='rnnt', verbose=False)
        else:
            model.change_decoding_strategy(decoder_type='ctc', verbose=False)
        for pen in (float(x) for x in args.penalties.split(',')):
            bp.value = pen
            t0 = time.time()
            cache = out / 'configs' / f'{head}_pen{pen}.hyps.jsonl'
            hyps = transcribe_bucketed(model, paths, durs, args.batch_seconds, cache)
            m, per = score(rows, hyps)
            d, i, e = del_ins(rows, hyps)
            words = sum(len(r['refs'][0].split()) for r in rows)
            rec = {'head': head, 'penalty': pen, 'chunk_ms': (right + 1) * 80, 'rows': len(rows),
                   'wer': round(m['wer'], 2), 'cer': round(m['cer'], 2),
                   'length_deficit_pct': round(100 * d / words, 2), 'length_excess_pct': round(100 * i / words, 2),
                   'empty_outputs': e, 'seconds': round(time.time() - t0, 1)}
            results.append(rec)
            print(json.dumps(rec), flush=True)
            (out / 'summary.json').write_text(json.dumps({'args': vars(args), 'results': results}, indent=1))
    print('P9_DONE', flush=True)


if __name__ == '__main__':
    main()
