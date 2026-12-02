"""Measure CPU-side optimisation options on the real streaming loop (Track 2 latency subset, 114 utterances).

For each variant: mean / median / p90 compute time of one streaming step, real-time factor, and WER on the
same utterances (SAPC scoring, best of both references). 114 utterances give a noisy WER (about +/- 1.5
points), enough to tell "free" from "costly" options; anything promising needs a full-Dev run.

Variants (160 ms chunks unless noted):
  threads 1 / 2 / 4 / 8          - torch intra-op threads (Track 2 gives 4 CPUs)
  int8                           - dynamic INT8 quantisation of every nn.Linear and the LSTM (no retraining)
  left context 70 / 40 / 20 / 10 - attention left context (frames of 80 ms) = size of the attention cache;
                                   the model was trained with 70 only, so smaller values are out of distribution
  chunk 560 ms                   - reference point

    python tools/opt_probe.py MODEL.nemo OUT.json [--n 114]
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SP))
DATA = Path.home() / 'Documents/speech-accessibility/external_data/sapc_dataroot'


def stream(m, rows, left, right):
    from sapc_text.text import best_reference_errors
    m.encoder.set_default_att_context_size([left, right])
    m.encoder.setup_streaming_params()
    cfg = m.encoder.streaming_cfg
    pick = (lambda v, first: (v[0] if first else v[1]) if isinstance(v, list) else v)
    chunk = (pick(cfg.chunk_size, True), pick(cfg.chunk_size, False))
    pre = (pick(cfg.pre_encode_cache_size, True), pick(cfg.pre_encode_cache_size, False))
    drop = cfg.drop_extra_pre_encoded
    step_ms, audio_s, errs, words = [], 0.0, 0, 0
    wall0 = time.perf_counter()
    for r in rows:
        x, _ = sf.read(str(DATA / r['audio_filepath']), dtype='float32')
        audio_s += len(x) / 16000
        cache = m.encoder.get_initial_cache_state(batch_size=1)
        prev_hyp = prev_pred = None
        buf = np.zeros(0, dtype=np.float32)
        idx, text = 0, ''
        pieces = [x[i:i + 1600] for i in range(0, len(x), 1600)]
        for piece in pieces + [None]:
            final = piece is None
            if not final:
                buf = np.concatenate([buf, piece])
            complete = max((len(buf) - 256) // 160 + 1, 0)
            if not final and complete < idx + chunk[0 if idx == 0 else 1]:
                continue
            feats, _ = m.preprocessor(input_signal=torch.from_numpy(buf).unsqueeze(0), length=torch.tensor([len(buf)]))
            while True:
                first = idx == 0
                size = chunk[0 if first else 1]
                end = idx + size
                last = final and end >= feats.shape[-1]
                if (not final and end > complete) or idx >= feats.shape[-1]:
                    break
                ch = feats[:, :, idx:end]
                if first:
                    pc = torch.zeros((1, feats.shape[1], pre[0]))
                else:
                    pc = feats[:, :, max(idx - pre[1], 0):idx]
                    if pc.shape[-1] < pre[1]:
                        pc = torch.cat([torch.zeros((1, feats.shape[1], pre[1] - pc.shape[-1])), pc], -1)
                xin = torch.cat([pc, ch], -1)
                ts = time.perf_counter()
                with torch.inference_mode():
                    prev_pred, texts, c0, c1, c2, prev_hyp = m.conformer_stream_step(
                        processed_signal=xin, processed_signal_length=torch.tensor([xin.shape[-1]]),
                        cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                        keep_all_outputs=last, previous_hypotheses=prev_hyp, previous_pred_out=prev_pred,
                        drop_extra_pre_encoded=0 if first else drop, return_transcription=True)
                step_ms.append((time.perf_counter() - ts) * 1000)
                cache = (c0, c1, c2)
                idx += size
                t = texts[0]
                text = t.text if hasattr(t, 'text') else str(t)
                if last:
                    break
            if final:
                break
        e, n = best_reference_errors(text, [r['norm_text_with_disfluency'], r['norm_text_without_disfluency']])
        errs += e
        words += n
    wall = time.perf_counter() - wall0
    return {'chunk_frames': list(chunk), 'step_ms_mean': round(st.mean(step_ms), 2), 'step_ms_median': round(st.median(step_ms), 2),
            'step_ms_p90': round(sorted(step_ms)[int(0.9 * len(step_ms))], 2), 'steps': len(step_ms),
            'rtf': round(wall / audio_s, 4), 'wer_114': round(100 * errs / max(words, 1), 2), 'words': words}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('out')
    p.add_argument('--n', type=int, default=114)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    from nemo.collections.asr.models import ASRModel
    from pilots.decoding import set_decoding

    def load():
        m = ASRModel.restore_from(a.model, map_location='cpu').eval()
        m.preprocessor.featurizer.dither = 0.0
        m.preprocessor.featurizer.pad_to = 0
        set_decoding(m, 'rnnt')
        return m
    rows = list(csv.DictReader((DATA / 'manifest' / 'Dev_streaming.csv').open()))[:a.n]
    out = {'model': a.model, 'utterances': len(rows), 'variants': []}

    def run(name, m, threads=4, left=70, right=1, note=''):
        torch.set_num_threads(threads)
        r = {'name': name, 'threads': threads, 'left': left, 'right': right, 'note': note, **stream(m, rows, left, right)}
        out['variants'].append(r)
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(r), flush=True)
    m = load()
    run('baseline (fp32, 4 threads, left 70)', m)
    for t in (1, 2, 8):
        run(f'{t} thread' + ('s' if t > 1 else ''), m, threads=t)
    for left in (40, 20, 10):
        run(f'left context {left} frames ({left * 80 / 1000:.1f} s)', m, left=left, note='not trained for this context')
    run('chunk 560 ms', m, right=6)
    q = torch.ao.quantization.quantize_dynamic(load(), {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8)
    try:
        run('INT8 dynamic (Linear + LSTM), 4 threads', q, note='no retraining')
        run('INT8 dynamic, 1 thread', q, threads=1, note='no retraining')
        run('INT8 dynamic, 2 threads', q, threads=2, note='no retraining')
    except Exception as exc:  # noqa: BLE001
        out['int8_error'] = f'{type(exc).__name__}: {exc}'[:400]
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps({'int8_error': out['int8_error']}), flush=True)
    print('OPT_PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
