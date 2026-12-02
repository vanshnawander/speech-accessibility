"""P6e: what does model.transcribe() change that breaks later cache-aware streaming?

P6d: streaming on a fresh model matches offline (33.81 vs 33.68); the same streaming code
after one model.transcribe() call gives 37.6. This snapshots every parameter, every buffer
(including non-persistent ones such as positional encodings) and the encoder's scalar
attributes before and after transcribe(), reports what changed, then tries restoring the
changed state to see whether streaming WER comes back.
"""
import argparse
import copy
import json
import os
from pathlib import Path

import torch

from pilots.p0_context_sweep import as_texts, read_rows
from pilots.p2_eval_sets import MODEL
from pilots.p6d_stream_harness import direct
from pilots.scoring import score


def tensors(model):
    out = {f'param:{k}': v.detach().clone() for k, v in model.named_parameters()}
    out.update({f'buffer:{k}': v.detach().clone() for k, v in model.named_buffers()})
    return out


def scalars(module, prefix='encoder'):
    out = {}
    for name, sub in module.named_modules(prefix=prefix):
        for k, v in vars(sub).items():
            if k.startswith('_') and k not in ('_streaming_cfg',):
                continue
            if isinstance(v, (int, float, bool, str)) or (isinstance(v, (list, tuple)) and len(v) < 8):
                out[f'{name}.{k}'] = v
            elif isinstance(v, torch.Tensor) and v.numel() < 64:
                out[f'{name}.{k}'] = v.tolist()
    return out


def diff_tensors(a, b):
    changed = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            changed.append({'name': k, 'change': 'added' if x is None else 'removed',
                            'shape': list((y if x is None else x).shape)})
        elif x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
            changed.append({'name': k, 'change': 'shape/dtype/device', 'before': [list(x.shape), str(x.dtype), str(x.device)],
                            'after': [list(y.shape), str(y.dtype), str(y.device)]})
        elif not torch.equal(x, y):
            changed.append({'name': k, 'change': 'values', 'max_abs_diff': float((x.float() - y.float()).abs().max())})
    return changed


def wer_of(rows, hyps):
    return round(score(rows, hyps)[0]['wer'], 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--context', default='70,0')
    p.add_argument('--out', default=os.path.join('results', 'p6e_' + os.environ.get('SLURM_JOB_ID', 'local')))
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

    result = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    with torch.inference_mode():
        t0, s0 = tensors(model), scalars(model.encoder)
        enc_modules0 = {n: copy.copy(vars(m)) for n, m in model.encoder.named_modules()}
        result['stream_fresh'] = wer_of(rows, direct(model, paths)[0])
        t1, s1 = tensors(model), scalars(model.encoder)
        result['changed_by_streaming_only'] = {
            'tensors': diff_tensors(t0, t1)[:20],
            'scalars': {k: [s0.get(k), s1.get(k)] for k in set(s0) | set(s1) if s0.get(k) != s1.get(k)}}

        model.transcribe(paths, batch_size=16, verbose=False)
        t2, s2 = tensors(model), scalars(model.encoder)
        result['changed_by_transcribe'] = {
            'tensors': diff_tensors(t1, t2)[:40],
            'scalars': {k: [s1.get(k), s2.get(k)] for k in set(s1) | set(s2) if s1.get(k) != s2.get(k)}}
        print(json.dumps({'changed_by_transcribe': result['changed_by_transcribe']}, default=str)[:4000], flush=True)

        model.encoder.set_default_att_context_size([left, right])
        model.encoder.setup_streaming_params()
        result['stream_after_tx'] = wer_of(rows, direct(model, paths)[0])

        # Fix attempt 1: restore every changed tensor in place (buffers such as positional encodings).
        named = dict(model.named_parameters())
        named.update(dict(model.named_buffers()))
        restored = []
        for c in result['changed_by_transcribe']['tensors']:
            kind, name = c['name'].split(':', 1)
            tgt, src = named.get(name), t1.get(c['name'])
            if tgt is None or src is None:
                continue
            mod_name, _, attr = name.rpartition('.')
            mod = model.get_submodule(mod_name) if mod_name else model
            if tgt.shape == src.shape and tgt.dtype == src.dtype:
                tgt.copy_(src)
            elif kind == 'buffer':
                setattr(mod, attr, src.clone())
            restored.append(name)
        result['restored_tensors'] = restored
        result['stream_after_restore_tensors'] = wer_of(rows, direct(model, paths)[0])

        # Fix attempt 2: also restore encoder module attributes (e.g. max_audio_length, masks).
        reset = []
        for n, m in model.encoder.named_modules():
            before = enc_modules0.get(n, {})
            for k, v in before.items():
                if k in ('_parameters', '_buffers', '_modules', 'training'):
                    continue
                now = vars(m).get(k)
                same = (now is v) or (isinstance(v, (int, float, bool, str, type(None))) and now == v)
                if not same:
                    try:
                        setattr(m, k, v)
                        reset.append(f'{n}.{k}')
                    except Exception:  # noqa: BLE001 - read-only attribute, skip
                        pass
        model.encoder.setup_streaming_params()
        result['reset_attributes'] = reset[:60]
        result['stream_after_restore_all'] = wer_of(rows, direct(model, paths)[0])

    for k in ('stream_fresh', 'stream_after_tx', 'stream_after_restore_tensors', 'stream_after_restore_all'):
        print(json.dumps({k: result[k]}), flush=True)
    print(json.dumps({'reset_attributes': result['reset_attributes']}), flush=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=1, default=str))
    print('P6E_DONE', flush=True)


if __name__ == '__main__':
    main()
