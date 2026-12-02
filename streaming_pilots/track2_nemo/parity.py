"""Acceptance checks A (feature parity) and B (transcript parity) for the Track 2 wrapper.

Run from streaming_pilots/:
    conda run --no-capture-output -n fi-bench python track2_nemo/parity.py

A  incremental log-mel frames (100 ms chunks, and random chunk sizes) vs model.preprocessor on the
   whole file.
B  wrapper final transcripts (100 ms chunks, unpaced) vs
     - NeMo's own CacheAwareStreamingAudioBuffer streaming (pilots.p6b/p6c verified code), and
     - offline masked inference, model.transcribe with the same attention context,
   for contexts [70,1] and [70,6], RNN-T (required) and CTC.
Greedy decoding only. Writes results/latency_large_all/parity.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np
import torch

from common import RESULTS, read_wave, streaming_rows
from model import Model
from pilots.p0_context_sweep import as_texts
from pilots.p6b_encoder_diff import stream_encode
from pilots.p6c_stream_decode import ctc_text, nemo_chunks
from pilots.scoring import score


def run_wrapper(m, wav, sizes=None):
    m.reset()
    pos, i = 0, 0
    while pos < len(wav):
        n = 1600 if sizes is None else sizes[i % len(sizes)]
        m.accept_chunk(wav[pos:pos + n])
        pos += n
        i += 1
    return m.input_finished()


def feature_parity(m, rows):
    m.keep_features = True
    rng = np.random.default_rng(1)
    out = []
    for r in rows:
        wav = read_wave(r['path'])
        with torch.inference_mode():
            ref, ref_len = m.model.preprocessor(input_signal=torch.from_numpy(wav)[None],
                                                length=torch.tensor([len(wav)]))
        rec = {'id': r['id'], 'frames_offline': int(ref.shape[-1]), 'offline_valid_len': int(ref_len[0])}
        for name, sizes in (('chunks_100ms', None),
                            ('chunks_random', [int(x) for x in rng.integers(1, 4000, size=64)])):
            run_wrapper(m, wav, sizes)
            inc = torch.cat(m.all_feats, dim=-1)
            same_shape = inc.shape == ref.shape
            t = min(inc.shape[-1], ref.shape[-1])
            d = (inc[..., :t] - ref[..., :t]).abs()
            rec[name] = {'frames': int(inc.shape[-1]), 'same_shape': bool(same_shape),
                         'max_abs_diff': float(d.max()),
                         'max_abs_diff_excluding_last_frame': float(d[..., :t - 1].max()) if t > 1 else 0.0}
        out.append(rec)
    m.keep_features = False
    m.reset()
    summary = {'recordings': len(out)}
    for name in ('chunks_100ms', 'chunks_random'):
        summary[name] = {
            'max_abs_diff': max(o[name]['max_abs_diff'] for o in out),
            'max_abs_diff_excluding_last_frame': max(o[name]['max_abs_diff_excluding_last_frame'] for o in out),
            'frame_count_mismatches': sum(not o[name]['same_shape'] for o in out),
            'frames_compared': sum(o[name]['frames'] for o in out)}
    return summary, out


def nemo_buffer_stream(m, path):
    """Reference: whole file through NeMo's CacheAwareStreamingAudioBuffer, then chunk-wise greedy decode."""
    with torch.inference_mode():
        _, enc, sizes = stream_encode(m.model, path)
        chunks = [c for c in torch.split(enc, sizes, dim=-1) if c.shape[-1] > 0]
        if m.head == 'rnnt':
            return nemo_chunks(m.model, chunks)
        ids = []
        for c in chunks:
            ids.extend(m.model.ctc_decoder(encoder_output=c).argmax(-1).flatten().tolist())
        return ctc_text(m.model, ids)


def transcript_parity(m, rows, context, head, batch_size):
    m.configure(context, head)
    t0 = time.perf_counter()
    wrapper = [run_wrapper(m, read_wave(r['path'])) for r in rows]
    t_wrapper = time.perf_counter() - t0
    m.flush_short_tail = True   # optional variant: also encode the short tail NeMo's buffer drops
    wrapper_flush = [run_wrapper(m, read_wave(r['path'])) for r in rows]
    m.flush_short_tail = False
    buffer_ref = [nemo_buffer_stream(m, r['path']).strip() for r in rows]
    # Offline masked inference with the same attention context.
    if head == 'ctc':
        m.model.change_decoding_strategy(decoder_type='ctc', verbose=False)
    m.model.encoder.set_default_att_context_size(context)
    with torch.inference_mode():
        offline = [t.strip() for t in as_texts(m.model.transcribe([r['path'] for r in rows],
                                                                  batch_size=batch_size, verbose=False))]
    m.configure(context, head)  # transcribe() leaves submodules in training mode; this re-applies eval()
    res = {'context': context, 'head': head, 'n': len(rows), 'wrapper_seconds': round(t_wrapper, 1)}
    for name, ref in (('nemo_buffer_streaming', buffer_ref), ('offline_masked_transcribe', offline)):
        diffs = [{'id': r['id'], 'wrapper': a, name: b} for r, a, b in zip(rows, wrapper, ref) if a != b]
        res[f'identical_to_{name}'] = len(rows) - len(diffs)
        res[f'differences_vs_{name}'] = diffs
    fdiffs = [{'id': r['id'], 'wrapper_flush_short_tail': a, 'offline_masked_transcribe': b}
              for r, a, b in zip(rows, wrapper_flush, offline) if a != b]
    res['flush_short_tail_identical_to_offline_masked_transcribe'] = len(rows) - len(fdiffs)
    res['flush_short_tail_differences_vs_offline'] = fdiffs
    # Which recordings lose their tail: frames left after the last full chunk < one subsampling window.
    first_chunk, chunk = m.scfg.chunk_size
    tails = []
    for r in rows:
        n = 1 + len(read_wave(r['path'])) // m.hop
        rem = (n - first_chunk) % chunk if n >= first_chunk else n
        tails.append(0 < rem < m.sampling_frames[1])
    res['recordings_with_dropped_tail'] = sum(tails)
    by_id = {r['id']: t for r, t in zip(rows, tails)}
    res['offline_differences_that_have_dropped_tail'] = sum(
        by_id[d['id']] for d in res['differences_vs_offline_masked_transcribe'])
    for name, hyps in (('wrapper', wrapper), ('wrapper_flush_short_tail', wrapper_flush),
                       ('nemo_buffer_streaming', buffer_ref),
                       ('offline_masked_transcribe', offline)):
        metrics, _ = score(rows, hyps)
        res[f'wer_{name}'] = round(metrics['wer'], 3)
        res[f'cer_{name}'] = round(metrics['cer'], 3)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=0, help='recordings (0 = all 123)')
    p.add_argument('--heads', default='rnnt,ctc')
    p.add_argument('--contexts', default='70,1;70,6')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--out', default=str(RESULTS / 'parity.json'))
    args = p.parse_args()
    os.environ['TRACK2_NEMO_THREADS'] = str(args.threads)
    os.environ.pop('TRACK2_NEMO_STATS', None)
    rows = streaming_rows()
    rows = rows[:args.n] if args.n else rows
    m = Model()
    report = {'n_recordings': len(rows), 'torch_threads': torch.get_num_threads(),
              'cuda_available': torch.cuda.is_available()}
    report['feature_parity'], per_utt = feature_parity(m, rows)
    print(json.dumps({'A_feature_parity': report['feature_parity']}), flush=True)
    report['transcript_parity'] = []
    for ctx in args.contexts.split(';'):
        context = [int(x) for x in ctx.split(',')]
        for head in args.heads.split(','):
            res = transcript_parity(m, rows, context, head, args.batch_size)
            report['transcript_parity'].append(res)
            print(json.dumps({k: v for k, v in res.items() if 'differences_vs' not in k}), flush=True)
            for k in ('differences_vs_nemo_buffer_streaming', 'differences_vs_offline_masked_transcribe',
                      'flush_short_tail_differences_vs_offline'):
                for d in res[k][:12]:
                    print('  DIFF', k, json.dumps(d, ensure_ascii=False), flush=True)
    report['feature_parity_per_recording'] = per_utt
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('PARITY_DONE', args.out, flush=True)


if __name__ == '__main__':
    main()
