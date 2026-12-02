"""Depth up-scaling of a trained cache-aware FastConformer (as in SOLAR): insert copies of
existing encoder layers so the model gets deeper without starting from scratch. The new layers
start as exact copies of their neighbour, so the network is initially slightly off its trained
function and fine-tuning recovers and then uses the extra capacity.

The config's n_layers is updated, so the saved .nemo restores with plain ASRModel.restore_from.
CPU cost grows linearly with depth (17 -> 24 layers: about +40% encoder time per chunk).
"""
import copy
import json

import torch


def grow(model, after):
    """after: indices (0-based, in the ORIGINAL numbering) after which a copy of that layer is
    inserted, e.g. [2, 4, 6, 8, 10, 12, 14] turns 17 layers into 24."""
    enc = model.encoder
    old = list(enc.layers)
    new = []
    for i, layer in enumerate(old):
        new.append(layer)
        if i in after:
            new.append(copy.deepcopy(layer))
    enc.layers = torch.nn.ModuleList(new)
    probs = list(getattr(enc, 'layer_drop_probs', [0.0] * len(old)))
    if any(probs):
        raise SystemExit('grow_layers: stochastic depth is on; recompute layer_drop_probs first')
    enc.layer_drop_probs = [0.0] * len(new)
    enc.n_layers = len(new)
    from omegaconf import open_dict
    with open_dict(model.cfg):
        model.cfg.encoder.n_layers = len(new)
    enc.setup_streaming_params()
    print(json.dumps({'grow_layers': {'from': len(old), 'to': len(new), 'after': sorted(after),
                                      'encoder_params_m': round(sum(p.numel() for p in enc.parameters()) / 1e6, 1)}}),
          flush=True)
    return model
