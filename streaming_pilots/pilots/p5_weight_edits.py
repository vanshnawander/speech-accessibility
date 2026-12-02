"""P5: outlier weights, super-weight ablation, outlier-aware quantization, and weight interpolation.

Training-free edits of a streaming FastConformer (pretrained or a P1 .nemo):

  census  per-layer weight outlier statistics and activation outliers (forward hooks on
          real Dev audio). Massive activations: channels whose max |activation| is far above
          the layer median (Sun et al., 2024).
  super   super-weight test (Yu et al., 2024): score each weight as |W[o,i]| * max|x_i|,
          zero the top candidates one at a time and measure Dev WER, against two controls
          (random weights of matched magnitude, and each layer's largest-|w| weight).
  quant   fake-quantize every encoder linear / pointwise-conv weight per output channel to
          INT8 or INT4: naive, keeping the top-k super-weight candidates in full precision,
          and percentile clipping.
  actq    W8A8: activations fake-quantized to INT8 at every edited layer's input (dynamic,
          per tensor or per token, as CPU INT8 runtimes do), with and without SmoothQuant
          migration (Xiao et al., 2023): x/s and W*s per input channel, exact in full
          precision, s_j = max|x_j|^a / max|W_j|^(1-a) from calibration audio.
  interp  WiSE-FT style edit theta(a) = theta_base + a * (theta_b - theta_base) between two
          models of the same architecture, scored on every eval set.

Writes results/<run>/{summary.json, census.json}.
"""
import argparse
import copy
import json
import os
import random
from pathlib import Path

import torch
from torch import nn

from pilots.p0_context_sweep import MODEL, as_texts, read_rows
from pilots.scoring import score


def load(model_ref):
    from nemo.collections.asr.models import ASRModel

    model = (ASRModel.restore_from(model_ref) if model_ref.endswith('.nemo')
             else ASRModel.from_pretrained(model_ref)).eval().cuda()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    return model


def editable(model):
    """Encoder linear layers and pointwise (kernel-1) convolutions, by qualified name."""
    out = {}
    for name, mod in model.encoder.named_modules():
        if isinstance(mod, nn.Linear) or (isinstance(mod, nn.Conv1d) and mod.kernel_size == (1,)):
            out[name] = mod
    return out


def weight_matrix(mod):
    w = mod.weight.data
    return w.view(w.shape[0], -1)


def wer(model, rows, paths, head, batch_size):
    model.change_decoding_strategy(decoder_type=head)
    with torch.inference_mode():
        hyps = as_texts(model.transcribe(paths, batch_size=batch_size, verbose=False))
    return round(score(rows, hyps)[0]['wer'], 2)


def input_maxima(model, mods, paths, batch_size):
    """max |x_i| per input channel of every module, over real audio."""
    maxima, hooks = {}, []

    def hook(name):
        def fn(mod, inputs, _out):
            x = inputs[0].detach()
            if isinstance(mod, nn.Conv1d):  # (B, C, T) -> channels last
                x = x.transpose(1, 2)
            m = x.abs().reshape(-1, x.shape[-1]).amax(0).float()
            maxima[name] = torch.maximum(maxima[name], m) if name in maxima else m
        return fn

    for name, mod in mods.items():
        hooks.append(mod.register_forward_hook(hook(name)))
    with torch.inference_mode():
        model.transcribe(paths, batch_size=batch_size, verbose=False)
    for h in hooks:
        h.remove()
    return maxima


def census(mods, maxima):
    layers = []
    for name, mod in mods.items():
        w = weight_matrix(mod).float()
        flat = w.flatten()
        std = flat.std().item()
        kurt = (((flat - flat.mean()) / max(std, 1e-12)) ** 4).mean().item()
        rec = {'layer': name, 'shape': list(w.shape), 'max_abs_w_over_std': round(flat.abs().max().item() / max(std, 1e-12), 1),
               'kurtosis': round(kurt, 1)}
        if name in maxima:
            act = maxima[name]
            med = act.median().item()
            top = int(act.argmax())
            rec.update({'max_act': round(act.max().item(), 2), 'act_max_over_median': round(act.max().item() / max(med, 1e-6), 1),
                        'max_act_channel': top})
        layers.append(rec)
    return layers


def super_candidates(mods, maxima, k):
    cands = []
    for name, mod in mods.items():
        if name not in maxima:
            continue
        w = weight_matrix(mod).float().abs()
        s = w * maxima[name][None, : w.shape[1]]
        flat = s.flatten()
        vals, idx = flat.topk(min(3, flat.numel()))
        for v, i in zip(vals.tolist(), idx.tolist()):
            cands.append({'layer': name, 'out': i // w.shape[1], 'in': i % w.shape[1], 'score': v,
                          'w': weight_matrix(mod)[i // w.shape[1], i % w.shape[1]].item()})
    return sorted(cands, key=lambda c: -c['score'])[:k]


def zero_weights(mods, entries):
    saved = []
    for e in entries:
        w = weight_matrix(mods[e['layer']])
        saved.append((e, w[e['out'], e['in']].item()))
        w[e['out'], e['in']] = 0.0
    return saved


def restore(mods, saved):
    for e, v in saved:
        weight_matrix(mods[e['layer']])[e['out'], e['in']] = v


def fake_quant(mods, bits, keep=(), clip_pct=None):
    """Symmetric per-output-channel quantization in place; `keep` entries stay exact."""
    qmax = 2 ** (bits - 1) - 1
    for name, mod in mods.items():
        w = weight_matrix(mod)
        exact = [(e['out'], e['in'], w[e['out'], e['in']].item()) for e in keep if e['layer'] == name]
        for o, i, _ in exact:
            w[o, i] = 0.0  # protected weights do not set the channel scale
        a = w.abs()
        limit = torch.quantile(a.float(), clip_pct / 100, dim=1, keepdim=True).to(w.dtype) if clip_pct else a.amax(1, keepdim=True)
        scale = (limit / qmax).clamp_min(1e-12)
        w.copy_(torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale)
        for o, i, v in exact:
            w[o, i] = v


def fq(x, bits=8, per_token=False):
    qmax = 2 ** (bits - 1) - 1
    amax = x.abs().amax(-1, keepdim=True) if per_token else x.abs().amax()
    scale = (amax / qmax).clamp_min(1e-12)
    return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale


def act_quant(model, mods, maxima, alpha, per_token):
    """Install INT8 input fake-quant (optionally after SmoothQuant migration); return an undo fn."""
    hooks, saved = [], {}
    for name, mod in mods.items():
        if name not in maxima:
            continue
        s = None
        if alpha is not None:
            w = weight_matrix(mod)
            wmax = w.abs().amax(0).float().clamp_min(1e-5)
            s = (maxima[name].clamp_min(1e-5) ** alpha / wmax ** (1 - alpha)).clamp(1e-2, 1e2)
            saved[name] = w.clone()
            w.mul_(s.to(w.dtype)[None, :])  # W' = W * s  (columns)
        is_conv = isinstance(mod, nn.Conv1d)

        def pre(m, inputs, s=s, is_conv=is_conv):
            x = inputs[0]
            if is_conv:
                x = x.transpose(1, 2)
            if s is not None:
                x = x / s.to(x.dtype)  # x' = x / s, so W' x' = W x before quantization
            x = fq(x, 8, per_token)
            if is_conv:
                x = x.transpose(1, 2)
            return (x, *inputs[1:])
        hooks.append(mod.register_forward_pre_hook(pre))

    def undo():
        for h in hooks:
            h.remove()
        for name, w in saved.items():
            weight_matrix(mods[name]).copy_(w)
    return undo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL)
    p.add_argument('--model-b', default=None, help='second model (.nemo) for interp')
    p.add_argument('--modes', default='census,super,quant')
    p.add_argument('--dev-manifest', default=os.path.join(os.environ.get('EVAL_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--calib-n', type=int, default=100)
    p.add_argument('--eval-n', type=int, default=300)
    p.add_argument('--k', type=int, default=20)
    p.add_argument('--context', default='70,13')
    p.add_argument('--head', default='ctc')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--interp-sets', default='sapc=dev1000.jsonl,libri_test_clean=libri_test_clean.jsonl,libri_test_other=libri_test_other.jsonl')
    p.add_argument('--interp-limit', type=int, default=500)
    p.add_argument('--alphas', default='0,0.25,0.5,0.75,1.0,1.25')
    p.add_argument('--out', default=os.path.join('results', 'p5_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)
    left, right = (int(x) for x in args.context.split(','))
    rows_all = read_rows(args.dev_manifest, 0)
    # Calibration and evaluation use disjoint Dev rows.
    calib_rows, eval_rows = rows_all[: args.calib_n], rows_all[args.calib_n: args.calib_n + args.eval_n]
    to_paths = lambda rs: [str(Path(args.audio_root) / r['audio_filepath']) for r in rs]
    summary = {'args': vars(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    save = lambda: (out / 'summary.json').write_text(json.dumps(summary, indent=1))

    model = load(args.model)
    model.encoder.set_default_att_context_size([left, right])
    mods = editable(model)
    modes = args.modes.split(',')
    maxima = None
    if any(m in modes for m in ('census', 'super', 'quant', 'actq')):
        maxima = input_maxima(model, mods, to_paths(calib_rows), args.batch_size)
        base = wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)
        summary['baseline_wer'] = base
        print(json.dumps({'baseline_wer': base, 'eval_n': len(eval_rows)}), flush=True)

    if 'census' in modes:
        layers = census(mods, maxima)
        (out / 'census.json').write_text(json.dumps(layers, indent=1))
        summary['census_top'] = sorted(layers, key=lambda r: -r.get('act_max_over_median', 0))[:10]
        print(json.dumps({'census_top_massive': summary['census_top'][:5]}), flush=True)
        save()

    cands = super_candidates(mods, maxima, args.k) if maxima is not None else []
    if 'super' in modes:
        single = []
        for c in cands:
            saved = zero_weights(mods, [c])
            single.append({**c, 'wer_zeroed': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
            restore(mods, saved)
            print(json.dumps(single[-1]), flush=True)
        # Controls: random weights of matched magnitude, and each layer's largest weight.
        controls = []
        for c in cands[:5]:
            w = weight_matrix(mods[c['layer']])
            target = abs(c['w'])
            close = (w.abs() - target).abs().flatten().topk(50, largest=False).indices.tolist()
            pick = random.choice(close)
            ctrl = {'layer': c['layer'], 'out': pick // w.shape[1], 'in': pick % w.shape[1], 'kind': 'matched_magnitude'}
            saved = zero_weights(mods, [ctrl])
            controls.append({**ctrl, 'wer_zeroed': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
            restore(mods, saved)
        largest = []
        for name, mod in mods.items():
            w = weight_matrix(mod)
            i = int(w.abs().argmax())
            largest.append({'layer': name, 'out': i // w.shape[1], 'in': i % w.shape[1], 'kind': 'layer_max_abs'})
        saved = zero_weights(mods, largest)
        controls.append({'kind': 'all_layer_max_abs_zeroed', 'count': len(largest),
                         'wer_zeroed': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
        restore(mods, saved)
        saved = zero_weights(mods, cands)
        controls.append({'kind': f'top{len(cands)}_candidates_zeroed_together',
                         'wer_zeroed': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
        restore(mods, saved)
        summary.update({'super_single': single, 'super_controls': controls})
        print(json.dumps({'controls': controls}), flush=True)
        save()

    if 'quant' in modes:
        state = copy.deepcopy(model.state_dict())
        damaging = [c for c in summary.get('super_single', cands)
                    if c.get('wer_zeroed', 1e9) - summary['baseline_wer'] > 1.0] or cands[:5]
        quant = []
        for bits in (8, 4):
            for variant, kw in (('naive', {}), ('keep_super', {'keep': damaging}), ('clip_99.99', {'clip_pct': 99.99}),
                                ('clip_99.9', {'clip_pct': 99.9})):
                fake_quant(mods, bits, **kw)
                quant.append({'bits': bits, 'variant': variant, 'kept_exact': len(kw.get('keep', ())),
                              'wer': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
                model.load_state_dict(state)
                print(json.dumps(quant[-1]), flush=True)
        summary['quant'] = quant
        save()

    if 'actq' in modes:
        if maxima is None:
            raise SystemExit('actq needs calibration maxima')
        actq = []
        for label, alpha, per_token, wbits in (('fp_weights_a8_tensor', None, False, None),
                                               ('fp_weights_a8_token', None, True, None),
                                               ('w8a8_tensor', None, False, 8),
                                               ('w8a8_tensor_smooth0.5', 0.5, False, 8),
                                               ('w8a8_tensor_smooth0.8', 0.8, False, 8),
                                               ('w8a8_token_smooth0.5', 0.5, True, 8)):
            state = copy.deepcopy(model.state_dict())
            undo = act_quant(model, mods, maxima, alpha, per_token)
            if wbits:
                fake_quant(mods, wbits)  # after migration, so weights are quantized as deployed
            actq.append({'variant': label, 'wer': wer(model, eval_rows, to_paths(eval_rows), args.head, args.batch_size)})
            undo()
            model.load_state_dict(state)
            print(json.dumps(actq[-1]), flush=True)
        summary['actq'] = actq
        save()

    if 'interp' in modes:
        if not args.model_b:
            raise SystemExit('interp needs --model-b')
        base_state = copy.deepcopy(model.state_dict())
        other = load(args.model_b).state_dict()
        shared = [k for k in base_state if k in other and base_state[k].shape == other[k].shape
                  and base_state[k].dtype.is_floating_point]
        sets = [s.split('=') for s in args.interp_sets.split(',')]
        curve = []
        for a in (float(x) for x in args.alphas.split(',')):
            edited = dict(base_state)
            for k in shared:
                edited[k] = base_state[k] + a * (other[k].to(base_state[k].device) - base_state[k])
            model.load_state_dict(edited)
            rec = {'alpha': a}
            for name, manifest in sets:
                path = Path(args.audio_root) / manifest
                if path.exists():
                    rs = read_rows(path, args.interp_limit)
                    rec[name] = wer(model, rs, to_paths(rs), args.head, args.batch_size)
            curve.append(rec)
            print(json.dumps(rec), flush=True)
        summary['interp'] = {'shared_tensors': len(shared), 'curve': curve}
        save()
    print('P5_DONE', flush=True)


if __name__ == '__main__':
    main()
