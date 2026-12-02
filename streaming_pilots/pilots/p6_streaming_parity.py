"""P6: why does true cache-aware streaming score worse than masked offline inference?

P0/P1 found streaming 3.5-7.6 WER points worse than offline masked inference, even at
trained contexts. This isolates candidate causes on one model and one context:

  offline_b16 / offline_b1   batching and padding in masked offline inference
  stream_nopad / stream_pad  NeMo's pad_and_drop_preencoded off / on in streaming
  stream_*_rows              per-utterance word-error difference against offline_b1

Writes results/<run>/summary.json with WER per variant and the utterances that differ most.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from pilots.p0_context_sweep import as_texts, read_rows
from pilots.p2_eval_sets import MODEL
from pilots.scoring import score


def stream(model, paths, pad_and_drop):
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    model.eval()  # transcribe() leaves submodules in training mode (P6e)
    model.encoder.setup_streaming_params()
    texts = []
    for path in paths:
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False,
                                             pad_and_drop_preencoded=pad_and_drop)
        buf.append_audio_file(path, stream_id=-1)
        cache = model.encoder.get_initial_cache_state(batch_size=1)
        prev_hyp = pred = None
        text = ''
        for step, (chunk, lengths) in enumerate(iter(buf)):
            drop = 0 if (step == 0 and not pad_and_drop) else model.encoder.streaming_cfg.drop_extra_pre_encoded
            with torch.inference_mode():
                pred, out, c0, c1, c2, prev_hyp = model.conformer_stream_step(
                    processed_signal=chunk, processed_signal_length=lengths,
                    cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                    keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyp,
                    previous_pred_out=pred, drop_extra_pre_encoded=drop, return_transcription=True)
            cache = (c0, c1, c2)
            if out:
                text = as_texts(out)[0]
        texts.append(text)
    return texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--context', default='70,0')
    p.add_argument('--head', default='rnnt')
    p.add_argument('--out', default=os.path.join('results', 'p6_' + os.environ.get('SLURM_JOB_ID', 'local')))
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
    model.change_decoding_strategy(decoder_type=args.head)
    rows = read_rows(args.manifest, args.n)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]

    variants = {}
    with torch.inference_mode():
        variants['offline_b16'] = as_texts(model.transcribe(paths, batch_size=16, verbose=False))
        variants['offline_b1'] = as_texts(model.transcribe(paths, batch_size=1, verbose=False))
    variants['stream_nopad'] = stream(model, paths, pad_and_drop=False)
    variants['stream_pad'] = stream(model, paths, pad_and_drop=True)

    ref = variants['offline_b1']
    summary = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'variants': {}}
    _, ref_rows = score(rows, ref)
    for name, hyps in variants.items():
        metrics, per_row = score(rows, hyps)
        diffs = sorted(
            ({'id': r['id'], 'duration': row['duration'], 'delta_word_errors': r['word_errors'] - b['word_errors'],
              'offline_b1': ref[i], name: hyps[i]}
             for i, (r, b, row) in enumerate(zip(per_row, ref_rows, rows))),
            key=lambda d: -abs(d['delta_word_errors']))
        summary['variants'][name] = {
            'wer': round(metrics['wer'], 2), 'cer': round(metrics['cer'], 2),
            'identical_to_offline_b1': sum(a.strip() == b.strip() for a, b in zip(hyps, ref)),
            'worst_differences': diffs[:5],
        }
        print(json.dumps({name: {k: v for k, v in summary['variants'][name].items() if k != 'worst_differences'}}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print('P6_DONE', flush=True)


if __name__ == '__main__':
    main()
