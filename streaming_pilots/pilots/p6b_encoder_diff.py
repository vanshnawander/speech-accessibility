"""P6b: locate the offline/streaming gap inside the model.

P6 showed batching is not the cause (offline b16 == b1) and true streaming is ~4 WER
points worse. This compares, per utterance:

  features      buffer features vs. model.preprocessor on the full file
  encoder       offline encoder output vs. concatenated cache-aware stream-step outputs,
                split into start / middle / end frames so a boundary bug shows up by position
  decoding      the streamed encoder output decoded in one offline greedy pass
                ("streamenc_offlinedec"). If that matches offline WER, the encoder is fine and
                the loss is in the streaming decode loop; if it matches streaming WER, the
                encoder outputs themselves differ.

Writes results/<run>/summary.json.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from pilots.p0_context_sweep import as_texts, read_rows
from pilots.p2_eval_sets import MODEL
from pilots.scoring import score


def texts_from(hyps):
    if isinstance(hyps, tuple):  # older NeMo: (best, all)
        hyps = hyps[0]
    return as_texts(hyps)


def stream_encode(model, path, pad_and_drop=False):
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False,
                                         pad_and_drop_preencoded=pad_and_drop)
    buf.append_audio_file(path, stream_id=-1)
    feats = buf.buffer.clone()
    cache = model.encoder.get_initial_cache_state(batch_size=1)
    outs, chunk_frames = [], []
    for step, (chunk, lengths) in enumerate(iter(buf)):
        drop = 0 if (step == 0 and not pad_and_drop) else model.encoder.streaming_cfg.drop_extra_pre_encoded
        res = model.encoder.cache_aware_stream_step(
            processed_signal=chunk, processed_signal_length=lengths,
            cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
            keep_all_outputs=buf.is_buffer_empty(), drop_extra_pre_encoded=drop)
        enc, enc_len = res[0], res[1]
        cache = (res[2], res[3], res[4])
        outs.append(enc[:, :, :int(enc_len[0])])
        chunk_frames.append(int(enc_len[0]))
    return feats, torch.cat(outs, dim=-1), chunk_frames


def rel_diff(a, b):
    """Per-frame relative L2 difference, a and b are [D, T]."""
    return ((a - b).norm(dim=0) / b.norm(dim=0).clamp_min(1e-6)).cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--context', default='70,0')
    p.add_argument('--edge', type=int, default=8, help='frames counted as start/end region')
    p.add_argument('--out', default=os.path.join('results', 'p6b_' + os.environ.get('SLURM_JOB_ID', 'local')))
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
    model.change_decoding_strategy(decoder_type='rnnt')
    model.encoder.setup_streaming_params()
    rows = read_rows(args.manifest, args.n)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]
    cfg = model.encoder.streaming_cfg
    info = {k: getattr(cfg, k, None) for k in ('chunk_size', 'shift_size', 'cache_drop_size', 'last_channel_cache_size',
                                                 'valid_out_len', 'pre_encode_cache_size', 'drop_extra_pre_encoded')}
    info = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in info.items()}
    info['normalize'] = str(model.cfg.preprocessor.get('normalize'))
    print(json.dumps({'streaming_cfg': info}, default=str), flush=True)

    hyp_offline, hyp_senc, per_utt = [], [], []
    region = {'start': [], 'middle': [], 'end': []}
    with torch.inference_mode():
        for row, path in zip(rows, paths):
            feats_s, enc_s, chunk_frames = stream_encode(model, path)
            import soundfile as sf
            wav, sr = sf.read(path, dtype='float32')
            sig = torch.from_numpy(wav).unsqueeze(0).cuda()
            feats_o, feats_len = model.preprocessor(input_signal=sig, length=torch.tensor([sig.shape[1]]).cuda())
            enc_o, enc_len_o = model.encoder(audio_signal=feats_o, length=feats_len)
            enc_o = enc_o[:, :, :int(enc_len_o[0])]
            t = min(enc_o.shape[-1], enc_s.shape[-1])
            tf = min(feats_o.shape[-1], feats_s.shape[-1])
            fdiff = float(((feats_o[0, :, :tf] - feats_s[0, :, :tf]).abs().max()))
            d = rel_diff(enc_s[0, :, :t], enc_o[0, :, :t])
            e = min(args.edge, t // 3)
            parts = {'start': d[:e], 'middle': d[e:t - e], 'end': d[t - e:]}
            for k, v in parts.items():
                if len(v):
                    region[k].append(float(v.mean()))
            first_bad = int((d > 0.05).nonzero()[0]) if bool((d > 0.05).any()) else None
            dec_o = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc_o, encoded_lengths=enc_len_o[:1].clamp(max=enc_o.shape[-1]))
            dec_s = model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc_s, encoded_lengths=torch.tensor([enc_s.shape[-1]], device=enc_s.device))
            hyp_offline.append(texts_from(dec_o)[0])
            hyp_senc.append(texts_from(dec_s)[0])
            per_utt.append({'id': row['id'], 'duration': row['duration'], 'frames_offline': int(enc_o.shape[-1]),
                            'frames_stream': int(enc_s.shape[-1]), 'n_chunks': len(chunk_frames),
                            'first_chunks': chunk_frames[:3], 'last_chunks': chunk_frames[-3:],
                            'feat_max_abs_diff': round(fdiff, 5), 'enc_rel_diff_mean': round(float(d.mean()), 4),
                            'enc_rel_diff_start': round(float(parts['start'].mean()), 4) if e else None,
                            'enc_rel_diff_end': round(float(parts['end'].mean()), 4) if e else None,
                            'first_frame_over_5pct': first_bad})

    m_off, _ = score(rows, hyp_offline)
    m_senc, _ = score(rows, hyp_senc)
    summary = {
        'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'streaming_cfg': info,
        'wer_offline_encoder_offline_decode': round(m_off['wer'], 2),
        'wer_stream_encoder_offline_decode': round(m_senc['wer'], 2),
        'identical_transcripts': sum(a.strip() == b.strip() for a, b in zip(hyp_offline, hyp_senc)),
        'enc_rel_diff_by_region_mean': {k: round(sum(v) / max(len(v), 1), 4) for k, v in region.items()},
        'frame_count_mismatches': sum(u['frames_offline'] != u['frames_stream'] for u in per_utt),
        'per_utterance': per_utt,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_utterance'}, default=str), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    print('P6B_DONE', flush=True)


if __name__ == '__main__':
    main()
