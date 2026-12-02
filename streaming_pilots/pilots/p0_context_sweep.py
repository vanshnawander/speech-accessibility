"""P0: how much context, lookahead, and which head does a small streaming encoder need?

Zero-shot sweep of NVIDIA's cache-aware streaming FastConformer (hybrid CTC + RNN-T,
80 ms frames) on the historical Dev-N subset, with no training:

  left attention context  L (frames of 80 ms)   -- does long history matter here?
  right context / chunk   R (chunk = R+1 frames) -- the lookahead latency knob
  decoder head            CTC vs RNN-T           -- is a label-context decoder worth it?

Each (L, R) is evaluated with the encoder's chunked-limited attention mask over whole
recordings, which is how cache-aware models are trained to match streaming. A true
cache-aware streaming pass on a sample checks that equivalence and measures per-chunk
compute. Only L values in the model's trained set are in-distribution; smaller L is a
deliberate out-of-distribution probe of how much history the encoder uses.

Writes results/<run>/{summary.json, configs/*.jsonl, streaming_parity.json}.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from pilots.scoring import by_group, score

MODEL = 'nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms'
FRAME_MS = 80


def read_rows(manifest, limit):
    rows = [json.loads(line) for line in open(manifest, encoding='utf-8') if line.strip()]
    return rows[:limit] if limit else rows


def as_texts(out):
    if isinstance(out, tuple):
        out = out[0]
    return [o if isinstance(o, str) else getattr(o, 'text', str(o)) for o in out]


def grid(spec):
    """'70:0,1,13;32:0,1' -> [(70,0),(70,1),(70,13),(32,0),(32,1)]; L rounded to whole chunks."""
    pairs = []
    for part in spec.split(';'):
        left, rights = part.split(':')
        for r in rights.split(','):
            r = int(r)
            chunk = r + 1
            left_frames = max(chunk, (int(left) // chunk) * chunk)
            if (left_frames, r) not in pairs:
                pairs.append((left_frames, r))
    return pairs


def streaming_pass(model, paths, left, right, head):
    """True cache-aware streaming (NeMo conformer_stream_step); returns texts and chunk times."""
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    # NeMo's transcribe() leaves encoder/decoder submodules in training mode (dropout on) via
    # unfreeze(); streaming after it was ~4 WER points worse until eval() is re-applied (P6d/P6e).
    model.eval()
    model.encoder.set_default_att_context_size([left, right])
    model.encoder.setup_streaming_params()
    texts, chunk_ms = [], []
    for path in paths:
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
        buf.append_audio_file(path, stream_id=-1)
        cache = model.encoder.get_initial_cache_state(batch_size=1)
        prev_hyp = pred = None
        text = ''
        for step, (chunk, lengths) in enumerate(iter(buf)):
            drop = 0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                pred, texts_out, c0, c1, c2, prev_hyp = model.conformer_stream_step(
                    processed_signal=chunk, processed_signal_length=lengths,
                    cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                    keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyp,
                    previous_pred_out=pred, drop_extra_pre_encoded=drop, return_transcription=True)
            torch.cuda.synchronize()
            chunk_ms.append((time.perf_counter() - t0) * 1000)
            cache = (c0, c1, c2)
            if texts_out:
                text = as_texts(texts_out)[0]
        texts.append(text)
    return texts, chunk_ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default=os.path.join(os.environ.get('DATA_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('DATA_ROOT', 'data'))
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--grid', default='70:0,1,13;32:0,1;16:0,1;8:0,1;4:0,1;2:0;1:0')
    p.add_argument('--heads', default='ctc,rnnt')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--parity-n', type=int, default=40)
    p.add_argument('--out', default=os.path.join('results', 'p0_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.manifest, args.limit)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]
    audio_hours = sum(r['duration'] for r in rows) / 3600

    model = ASRModel.from_pretrained(MODEL).eval().cuda()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    params = sum(p.numel() for p in model.parameters())
    meta = {
        'model': MODEL, 'params_total': params,
        'params_encoder': sum(p.numel() for p in model.encoder.parameters()),
        'trained_att_contexts': [list(c) for c in getattr(model.encoder, 'att_context_size_all', [])],
        'att_context_style': getattr(model.encoder, 'att_context_style', None),
        'rows': len(rows), 'audio_hours': round(audio_hours, 3),
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'node': os.environ.get('SLURMD_NODENAME'),
    }
    print(json.dumps(meta, indent=1), flush=True)

    results = []
    for head in args.heads.split(','):
        model.change_decoding_strategy(decoder_type=head)
        for left, right in grid(args.grid):
            model.encoder.set_default_att_context_size([left, right])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                hyps = as_texts(model.transcribe(paths, batch_size=args.batch_size, verbose=False))
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            metrics, per_row = score(rows, hyps)
            trained = [left, right] in meta['trained_att_contexts']
            rec = {
                'head': head, 'left_frames': left, 'right_frames': right,
                'left_seconds': left * FRAME_MS / 1000, 'chunk_ms': (right + 1) * FRAME_MS,
                'in_distribution': trained, **{k: round(v, 2) for k, v in metrics.items()},
                'wer_by_etiology': by_group(per_row), 'gpu_rtf': round(wall / (audio_hours * 3600), 5),
            }
            results.append(rec)
            print(json.dumps(rec), flush=True)
            with (out / 'configs' / f'{head}_L{left}_R{right}.jsonl').open('w', encoding='utf-8') as f:
                for r in per_row:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            (out / 'summary.json').write_text(json.dumps({'meta': meta, 'results': results}, indent=1))

    # Streaming parity and per-chunk compute on a sample, trained contexts only.
    parity = []
    sample = rows[: args.parity_n]
    sample_paths = paths[: args.parity_n]
    for head in args.heads.split(','):
        model.change_decoding_strategy(decoder_type=head)
        for left, right in [tuple(c) for c in meta['trained_att_contexts']] + [(70, 0), (70, 1)]:
            try:
                model.encoder.set_default_att_context_size([left, right])
                with torch.inference_mode():
                    offline = as_texts(model.transcribe(sample_paths, batch_size=args.batch_size, verbose=False))
                streamed, chunk_ms = streaming_pass(model, sample_paths, left, right, head)
                same = sum(a.strip() == b.strip() for a, b in zip(offline, streamed))
                m_off, _ = score(sample, offline)
                m_str, _ = score(sample, streamed)
                chunk_ms.sort()
                parity.append({
                    'head': head, 'left_frames': left, 'right_frames': right, 'n': len(sample),
                    'identical_transcripts': same, 'wer_offline_mask': round(m_off['wer'], 2),
                    'wer_streaming': round(m_str['wer'], 2),
                    'gpu_chunk_ms_p50': round(chunk_ms[len(chunk_ms) // 2], 2),
                    'gpu_chunk_ms_p95': round(chunk_ms[int(len(chunk_ms) * 0.95)], 2),
                })
            except Exception as exc:  # parity is diagnostic; keep the sweep's results
                parity.append({'head': head, 'left_frames': left, 'right_frames': right,
                               'error': f'{type(exc).__name__}: {exc}'[:500]})
            print(json.dumps(parity[-1]), flush=True)
            (out / 'streaming_parity.json').write_text(json.dumps(parity, indent=1))
    print('P0_DONE', flush=True)


if __name__ == '__main__':
    main()
