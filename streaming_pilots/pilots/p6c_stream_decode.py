"""P6c: fix the streaming decode loop.

P6b showed the cache-aware encoder matches offline (<1% relative frame difference) and that
decoding the *streamed* encoder output in one pass gives offline WER (33.8 vs 33.7). The
~4-point streaming loss therefore comes from decoding chunk by chunk with partial hypotheses.

This streams the encoder once per utterance, keeps each chunk's output, then decodes the
same chunks several ways:

  nemo_full              one NeMo decode of the concatenated chunks (reference)
  nemo_chunks_<cfg>      NeMo rnnt_decoder_predictions_tensor per chunk with partial
                         hypotheses (what conformer_stream_step does), for several greedy
                         configurations
  manual_rnnt_chunks     frame-synchronous greedy RNN-T that carries the prediction-network
                         state and last label across chunks (streamable by construction)
  manual_ctc_chunks      CTC greedy: argmax per chunk, collapse across chunk boundaries
  manual_ctc_full        same on the concatenated log-probs (should equal manual_ctc_chunks)

Writes results/<run>/summary.json.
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
from pilots.p2_eval_sets import MODEL
from pilots.p6b_encoder_diff import stream_encode
from pilots.scoring import score


def hyps_list(out):
    return out[0] if isinstance(out, tuple) else out


def nemo_chunks(model, chunks):
    prev = None
    for enc in chunks:
        lens = torch.tensor([enc.shape[-1]], device=enc.device)
        prev = hyps_list(model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=enc, encoded_lengths=lens, return_hypotheses=True, partial_hypotheses=prev))
    return as_texts(prev)[0] if prev else ''


def nemo_full(model, chunks):
    enc = torch.cat(chunks, dim=-1)
    out = model.decoding.rnnt_decoder_predictions_tensor(
        encoder_output=enc, encoded_lengths=torch.tensor([enc.shape[-1]], device=enc.device))
    return as_texts(hyps_list(out))[0]


class GreedyRNNT:
    """Frame-synchronous greedy RNN-T decoding whose whole state survives between chunks."""

    def __init__(self, model, max_symbols):
        self.model, self.max_symbols = model, max_symbols
        self.blank = model.decoder.blank_idx
        self.reset()

    def reset(self):
        self.tokens = []
        self.g, self.state = self.model.decoder.predict(None, None, add_sos=False, batch_size=1)[:2]

    def step(self, enc):  # enc [1, D, T]
        f = enc.transpose(1, 2)  # [1, T, D]
        for t in range(f.shape[1]):
            ft = f[:, t:t + 1]
            for _ in range(self.max_symbols):
                logits = self.model.joint.joint(ft, self.g)  # [1, 1, 1, V+1]
                k = int(logits.argmax(-1).flatten()[0])
                if k == self.blank:
                    break
                self.tokens.append(k)
                y = torch.tensor([[k]], device=enc.device)
                self.g, self.state = self.model.decoder.predict(y, self.state, add_sos=False, batch_size=1)[:2]

    def text(self):
        return self.model.tokenizer.ids_to_text(self.tokens)


def ctc_text(model, ids):
    blank = model.ctc_decoder.num_classes_with_blank - 1
    out, prev = [], None
    for k in ids:
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return model.tokenizer.ids_to_text(out)


def set_greedy(model, base_cfg, strategy, **greedy):
    cfg = copy.deepcopy(base_cfg)
    with open_dict(cfg):
        cfg.strategy = strategy
        for k, v in greedy.items():
            cfg.greedy[k] = v
    model.change_decoding_strategy(decoding_cfg=cfg, decoder_type='rnnt', verbose=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--context', default='70,0')
    p.add_argument('--out', default=os.path.join('results', 'p6c_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = (ASRModel.restore_from(args.model) if args.model.endswith('.nemo')
             else ASRModel.from_pretrained(args.model)).eval().cuda()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    left, right = (int(x) for x in args.context.split(','))
    model.encoder.set_default_att_context_size([left, right])
    model.change_decoding_strategy(decoder_type='rnnt', verbose=False)
    base_cfg = copy.deepcopy(model.cfg.decoding)
    max_symbols = int(base_cfg.greedy.get('max_symbols', 10) or 10)
    model.encoder.setup_streaming_params()
    rows = read_rows(args.manifest, args.n)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]

    variants, timing = {}, {}
    with torch.inference_mode():
        chunk_sets = []
        for path in paths:
            # stream_encode returns concatenated output; re-split by recording chunk sizes.
            _, enc, sizes = stream_encode(model, path)
            chunk_sets.append(list(torch.split(enc, sizes, dim=-1)))

        configs = {
            'default': (base_cfg.strategy, {}),
            'greedy_batch_loop_labels': ('greedy_batch', {'loop_labels': True}),
            # The frame-loop batch decoder builds a CUDA graph that Ada's driver cannot run.
            'greedy_batch_no_loop_labels': ('greedy_batch', {'loop_labels': False, 'use_cuda_graph_decoder': False}),
            'greedy_batch_no_cuda_graphs': ('greedy_batch', {'loop_labels': True, 'use_cuda_graph_decoder': False}),
            'greedy': ('greedy', {}),
        }
        for name, (strategy, greedy) in configs.items():
            try:
                set_greedy(model, base_cfg, strategy, **greedy)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(json.dumps({'config_failed': name, 'error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
                continue
            try:
                if name == 'default':
                    t0 = time.time()
                    variants['nemo_full'] = [nemo_full(model, c) for c in chunk_sets]
                    timing['nemo_full'] = time.time() - t0
                t0 = time.time()
                variants[f'nemo_chunks_{name}'] = [nemo_chunks(model, c) for c in chunk_sets]
                timing[f'nemo_chunks_{name}'] = time.time() - t0
            except Exception as exc:  # noqa: BLE001 - one decoder failing must not stop the others
                print(json.dumps({'decode_failed': name, 'error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
        set_greedy(model, base_cfg, base_cfg.strategy)

        t0 = time.time()
        texts = []
        for c in chunk_sets:
            dec = GreedyRNNT(model, max_symbols)
            for enc in c:
                dec.step(enc)
            texts.append(dec.text())
        variants['manual_rnnt_chunks'] = texts
        timing['manual_rnnt_chunks'] = time.time() - t0

        for name, full in (('manual_ctc_chunks', False), ('manual_ctc_full', True)):
            texts = []
            for c in chunk_sets:
                parts = [torch.cat(c, dim=-1)] if full else c
                ids = []
                for enc in parts:
                    ids.extend(model.ctc_decoder(encoder_output=enc).argmax(-1).flatten().tolist())
                texts.append(ctc_text(model, ids))
            variants[name] = texts

    ref = variants['nemo_full']
    summary = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
               'decoding_cfg': json.loads(json.dumps(dict(base_cfg), default=str)), 'variants': {}}
    for name, hyps in variants.items():
        m, _ = score(rows, hyps)
        diffs = [{'id': r['id'], 'nemo_full': a, name: b} for r, a, b in zip(rows, ref, hyps) if a.strip() != b.strip()]
        summary['variants'][name] = {'wer': round(m['wer'], 2), 'cer': round(m['cer'], 2),
                                     'identical_to_nemo_full': sum(a.strip() == b.strip() for a, b in zip(hyps, ref)),
                                     'seconds': round(timing.get(name, 0), 1), 'examples': diffs[:3]}
        print(json.dumps({name: {k: v for k, v in summary['variants'][name].items() if k != 'examples'}}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    print('P6C_DONE', flush=True)


if __name__ == '__main__':
    main()
