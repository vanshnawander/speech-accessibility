"""P6d: is the streaming gap an artifact of our streaming harness?

P6c decoded cache-aware encoder chunks (encoder.cache_aware_stream_step + RNN-T decoding with
partial hypotheses) and matched offline exactly (33.81, 80/80 identical). P0/P1/P6 measured
"true streaming" through NeMo's model.conformer_stream_step wrapper instead, after running
model.transcribe() on the same model, and got ~4 points worse. This runs both paths on one
model, before and after a transcribe() call, to see which factor causes the gap:

  direct_fresh        encoder step + decoding, model never transcribed
  wrapper_fresh       conformer_stream_step (the P0/P1/P6 harness), model never transcribed
  direct_after_tx     same as direct_fresh, after model.transcribe()
  wrapper_after_tx    same as wrapper_fresh, after model.transcribe()

For the first utterance where wrapper and direct differ, it also logs the per-chunk partial
transcripts of both, so the divergence point is visible.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from pilots.p0_context_sweep import as_texts, read_rows, streaming_pass
from pilots.p2_eval_sets import MODEL
from pilots.p6b_encoder_diff import stream_encode
from pilots.p6c_stream_decode import hyps_list
from pilots.scoring import score


def direct(model, paths, trace=False):
    texts, traces = [], []
    for path in paths:
        _, enc, sizes = stream_encode(model, path)
        prev, steps = None, []
        for chunk in torch.split(enc, sizes, dim=-1):
            prev = hyps_list(model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=chunk, encoded_lengths=torch.tensor([chunk.shape[-1]], device=chunk.device),
                return_hypotheses=True, partial_hypotheses=prev))
            if trace:
                steps.append(as_texts(prev)[0])
        texts.append(as_texts(prev)[0] if prev else '')
        traces.append(steps)
    return texts, traces


def wrapper_trace(model, path):
    """conformer_stream_step on one file, recording the partial transcript after each chunk."""
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    buf.append_audio_file(path, stream_id=-1)
    cache = model.encoder.get_initial_cache_state(batch_size=1)
    prev_hyp = pred = None
    steps = []
    for step, (chunk, lengths) in enumerate(iter(buf)):
        drop = 0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded
        pred, texts_out, c0, c1, c2, prev_hyp = model.conformer_stream_step(
            processed_signal=chunk, processed_signal_length=lengths,
            cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
            keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyp,
            previous_pred_out=pred, drop_extra_pre_encoded=drop, return_transcription=True)
        cache = (c0, c1, c2)
        steps.append(as_texts(texts_out)[0] if texts_out else None)
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--context', default='70,0')
    p.add_argument('--out', default=os.path.join('results', 'p6d_' + os.environ.get('SLURM_JOB_ID', 'local')))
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
    model.encoder.setup_streaming_params()
    rows = read_rows(args.manifest, args.n)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]

    def state():
        return {'training': model.training, 'dither': float(model.preprocessor.featurizer.dither),
                'pad_to': int(model.preprocessor.featurizer.pad_to),
                'att_context_size': list(model.encoder.att_context_size),
                'any_module_training': any(m.training for m in model.modules())}

    variants, states = {}, {}
    with torch.inference_mode():
        states['fresh'] = state()
        variants['direct_fresh'], _ = direct(model, paths)
        variants['wrapper_fresh'], _ = streaming_pass(model, paths, left, right, 'rnnt')
        variants['offline'] = as_texts(model.transcribe(paths, batch_size=16, verbose=False))
        states['after_transcribe'] = state()
        model.encoder.set_default_att_context_size([left, right])
        model.encoder.setup_streaming_params()
        variants['direct_after_tx'], _ = direct(model, paths)
        variants['wrapper_after_tx'], _ = streaming_pass(model, paths, left, right, 'rnnt')
        # NeMo's transcribe() ends with encoder/decoder unfreeze(), which flips every submodule
        # back to training mode (dropout on) while model.training stays False (P6e).
        states['after_transcribe_submodules_training'] = sum(m.training for m in model.encoder.modules())
        model.eval()
        variants['direct_after_tx_then_eval'], _ = direct(model, paths)
        variants['wrapper_after_tx_then_eval'], _ = streaming_pass(model, paths, left, right, 'rnnt')

        trace = None
        for i, (a, b) in enumerate(zip(variants['direct_fresh'], variants['wrapper_fresh'])):
            if a.strip() != b.strip():
                _, tr = direct(model, [paths[i]], trace=True)
                trace = {'id': rows[i]['id'], 'direct_final': a, 'wrapper_final': b,
                         'direct_steps': tr[0], 'wrapper_steps': wrapper_trace(model, paths[i])}
                first = next((k for k, (x, y) in enumerate(zip(trace['direct_steps'], trace['wrapper_steps']))
                              if (y or '') != x), None)
                trace['first_divergent_chunk'] = first
                trace['n_chunks'] = len(trace['direct_steps'])
                lo = max(0, (first or 0) - 2)
                trace['direct_steps'] = trace['direct_steps'][lo:lo + 8]
                trace['wrapper_steps'] = trace['wrapper_steps'][lo:lo + 8]
                break

    ref = variants['offline']
    summary = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'model_state': states,
               'variants': {}, 'first_divergence_trace': trace}
    for name, hyps in variants.items():
        m, _ = score(rows, hyps)
        summary['variants'][name] = {'wer': round(m['wer'], 2), 'cer': round(m['cer'], 2),
                                     'identical_to_offline': sum(a.strip() == b.strip() for a, b in zip(hyps, ref))}
        print(json.dumps({name: summary['variants'][name]}), flush=True)
    print(json.dumps({'model_state': states}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    print('P6D_DONE', flush=True)


if __name__ == '__main__':
    main()
