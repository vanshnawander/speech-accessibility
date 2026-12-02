"""CPU cost anatomy of one cache-aware streaming step, per component, with real latency-subset audio.

Streams utterances exactly like submission/nemo_track2/model.py (100 ms pieces, NeMo chunk schedule)
and times every component with forward hooks (perf_counter, torch threads as in Track 2):
  features (log-mel of the received audio), pre_encode (8x dw-striding subsampling), per encoder
  layer: ff1, attention/mixer, conv, ff2 (norms and residuals go to "layer other"), and the RNN-T
  prediction network + joint (greedy loop). Multiply-adds are counted from the real input shapes of
  every Linear / Conv / LSTM call. Parameters are counted per component.

Usage: python tools/profile_cpu.py MODEL.nemo OUT.json [--right 6] [--threads 4] [--n 40] [--grow 2,4,..] [--mamba]
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SP))
DATA = Path.home() / 'Documents/speech-accessibility/external_data/sapc_dataroot'


def macs_of(mod, inp, out):
    x = inp[0] if isinstance(inp, tuple) and inp else inp
    if not torch.is_tensor(x):
        return 0
    if isinstance(mod, torch.nn.Linear):
        return x.numel() // x.shape[-1] * mod.in_features * mod.out_features
    if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d)):
        o = out[0] if isinstance(out, tuple) else out
        k = int(np.prod(mod.kernel_size)) * (mod.in_channels // mod.groups)
        return o.numel() * k
    if isinstance(mod, torch.nn.LSTM):
        steps = x.shape[0] * x.shape[1] if x.dim() == 3 else x.shape[0]
        return steps * 4 * mod.hidden_size * (mod.input_size + mod.hidden_size) * mod.num_layers
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('out')
    p.add_argument('--right', type=int, default=6)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--grow', default='')
    p.add_argument('--mamba', action='store_true')
    p.add_argument('--label', default='')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from nemo.collections.asr.models import ASRModel
    if a.mamba:
        from pilots.mamba_mixer import load_converted
        m = load_converted(a.model)
    else:
        m = ASRModel.restore_from(a.model, map_location='cpu')
    if a.grow:
        from pilots.grow_layers import grow
        grow(m, [int(x) for x in a.grow.split(',')])
    m = m.eval()
    m.preprocessor.featurizer.dither = 0.0
    m.preprocessor.featurizer.pad_to = 0
    from pilots.decoding import set_decoding
    set_decoding(m, 'rnnt')
    m.encoder.set_default_att_context_size([70, a.right])
    m.encoder.setup_streaming_params()
    cfg = m.encoder.streaming_cfg
    pick = (lambda v, first: (v[0] if first else v[1]) if isinstance(v, list) else v)
    chunk = (pick(cfg.chunk_size, True), pick(cfg.chunk_size, False))
    pre = (pick(cfg.pre_encode_cache_size, True), pick(cfg.pre_encode_cache_size, False))
    drop = cfg.drop_extra_pre_encoded

    # ---- components and hooks
    comps = {'pre_encode': m.encoder.pre_encode, 'prediction_net': m.decoder, 'joint': m.joint}
    for i, layer in enumerate(m.encoder.layers):
        comps[f'L{i:02d}.ff1'] = layer.feed_forward1
        comps[f'L{i:02d}.mixer'] = layer.self_attn
        comps[f'L{i:02d}.conv'] = layer.conv
        comps[f'L{i:02d}.ff2'] = layer.feed_forward2
        comps[f'L{i:02d}.layer'] = layer
    t_acc, n_calls, mac_acc = defaultdict(float), defaultdict(int), defaultdict(int)
    starts = {}

    def pre_hook(name):
        def f(mod, inp):
            starts[name] = time.perf_counter()
        return f

    def post_hook(name):
        def f(mod, inp, out):
            t_acc[name] += time.perf_counter() - starts.pop(name, time.perf_counter())
            n_calls[name] += 1
        return f
    for name, mod in comps.items():
        if name in ('prediction_net', 'joint'):
            continue
        mod.register_forward_pre_hook(pre_hook(name))
        mod.register_forward_hook(post_hook(name))

    # Greedy RNN-T decoding calls decoder.predict / joint.joint directly, not forward(): wrap them.
    def timed(name, fn):
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            r = fn(*args, **kwargs)
            t_acc[name] += time.perf_counter() - t0
            n_calls[name] += 1
            return r
        return wrapper
    m.decoder.predict = timed('prediction_net', m.decoder.predict)
    m.joint.joint = timed('joint', m.joint.joint)
    owner = {}
    for name, mod in comps.items():
        if name.endswith('.layer'):
            continue
        for sub in mod.modules():
            owner.setdefault(sub, name)
    current = {'on': False}

    def mac_hook(mod, inp, out):
        if current['on']:
            mac_acc[owner.get(mod, 'other')] += macs_of(mod, inp, out)
    for sub in m.modules():
        if isinstance(sub, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.LSTM)):
            sub.register_forward_hook(mac_hook)
    params = {name: sum(p.numel() for p in mod.parameters()) for name, mod in comps.items()}

    # ---- utterances: the Track 2 latency subset
    rows = list(csv.DictReader((DATA / 'manifest' / 'Dev_streaming.csv').open()))[:a.n]
    step_ms, feat_ms, total_ms = [], [], []
    steps_total, audio_s = 0, 0.0
    wall0 = time.perf_counter()
    for r in rows:
        x, _ = sf.read(str(DATA / r['audio_filepath']), dtype='float32')
        audio_s += len(x) / 16000
        cache = m.encoder.get_initial_cache_state(batch_size=1)
        prev_hyp = prev_pred = None
        buf = np.zeros(0, dtype=np.float32)
        idx = 0
        pieces = [x[i:i + 1600] for i in range(0, len(x), 1600)]
        for pi, piece in enumerate(pieces + [None]):
            final = piece is None
            if not final:
                buf = np.concatenate([buf, piece])
            complete = max((len(buf) - 256) // 160 + 1, 0)
            need = idx + chunk[0 if idx == 0 else 1]
            if not final and complete < need:
                continue
            t0 = time.perf_counter()
            feats, _ = m.preprocessor(input_signal=torch.from_numpy(buf).unsqueeze(0), length=torch.tensor([len(buf)]))
            t1 = time.perf_counter()
            feat_ms.append((t1 - t0) * 1000)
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
                current['on'] = True
                ts = time.perf_counter()
                with torch.inference_mode():
                    prev_pred, texts, c0, c1, c2, prev_hyp = m.conformer_stream_step(
                        processed_signal=xin, processed_signal_length=torch.tensor([xin.shape[-1]]),
                        cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                        keep_all_outputs=last, previous_hypotheses=prev_hyp, previous_pred_out=prev_pred,
                        drop_extra_pre_encoded=0 if first else drop, return_transcription=True)
                step_ms.append((time.perf_counter() - ts) * 1000)
                current['on'] = False
                cache = (c0, c1, c2)
                idx += size
                steps_total += 1
                if last:
                    break
            total_ms.append((time.perf_counter() - t0) * 1000)
            if final:
                break
    wall = time.perf_counter() - wall0
    n_layers = len(m.encoder.layers)
    per_step = {k: 1000 * v / max(steps_total, 1) for k, v in t_acc.items()}
    agg = defaultdict(float)
    for k, v in per_step.items():
        if k.startswith('L') and not k.endswith('.layer'):
            agg['enc.' + k.split('.')[1]] += v
    layer_total = sum(v for k, v in per_step.items() if k.endswith('.layer'))
    agg['enc.layer_other'] = layer_total - sum(agg[k] for k in ('enc.ff1', 'enc.mixer', 'enc.conv', 'enc.ff2'))
    agg['pre_encode'] = per_step.get('pre_encode', 0)
    agg['prediction_net'] = per_step.get('prediction_net', 0)
    agg['joint'] = per_step.get('joint', 0)
    step_mean = st.mean(step_ms)
    agg['decode_loop_other'] = step_mean - layer_total - agg['pre_encode'] - agg['prediction_net'] - agg['joint']
    agg['features (per piece, whole buffer)'] = st.mean(feat_ms)
    macs = defaultdict(float)
    for k, v in mac_acc.items():
        kk = ('enc.' + k.split('.')[1]) if k.startswith('L') else k
        macs[kk] += v / max(steps_total, 1) / 1e6
    par = defaultdict(int)
    for k, v in params.items():
        if k.endswith('.layer'):
            continue
        par[('enc.' + k.split('.')[1]) if k.startswith('L') else k] += v
    par['total_model'] = sum(p.numel() for p in m.parameters())
    calls = {'prediction_net_calls_per_step': round(n_calls['prediction_net'] / max(steps_total, 1), 2),
             'joint_calls_per_step': round(n_calls['joint'] / max(steps_total, 1), 2)}
    out = {'calls': calls, 'label': a.label or Path(a.model).name, 'right_frames': a.right, 'chunk_ms': (a.right + 1) * 80,
           'chunk_frames': list(chunk), 'threads': a.threads, 'n_layers': n_layers, 'utterances': len(rows),
           'audio_seconds': round(audio_s, 1), 'steps': steps_total, 'wall_seconds': round(wall, 2),
           'rtf': round(wall / audio_s, 4), 'step_ms': {'mean': round(step_mean, 2), 'median': round(st.median(step_ms), 2),
                                                        'p90': round(sorted(step_ms)[int(0.9 * len(step_ms))], 2)},
           'per_step_ms': {k: round(v, 3) for k, v in sorted(agg.items())},
           'per_layer_ms': {k: round(v, 3) for k, v in per_step.items() if k.startswith('L')},
           'macs_per_step_M': {k: round(v, 2) for k, v in sorted(macs.items())},
           'params': dict(sorted(par.items()))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('label', 'chunk_ms', 'n_layers', 'rtf', 'step_ms', 'per_step_ms')}, indent=1))


if __name__ == '__main__':
    main()
