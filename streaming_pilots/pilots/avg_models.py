"""Average the weights of several fine-tuned .nemo models (same architecture and vocabulary).

Arms fine-tuned from the same start (recipe v3: natural / rebalanced / +speed) sit in one loss
basin, so a uniform average ("model soup") usually matches or beats the best arm and costs
nothing at inference. Float tensors are averaged with the given weights; integer buffers
(e.g. num_batches_tracked) are taken from the first model. Runs on CPU.

    python -m pilots.avg_models --models a/model.nemo,b/model.nemo [--weights 0.5,0.5] --out models/soup/model.nemo
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', required=True, help='comma-separated .nemo paths')
    p.add_argument('--weights', default=None, help='comma-separated, default uniform')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    paths = args.models.split(',')
    w = [float(x) for x in args.weights.split(',')] if args.weights else [1.0] * len(paths)
    if len(w) != len(paths):
        raise SystemExit('--weights must match --models')
    total = sum(w)
    w = [x / total for x in w]

    base = ASRModel.restore_from(paths[0], map_location='cpu')
    avg = {k: (v.clone().double() * w[0] if v.is_floating_point() else v.clone()) for k, v in base.state_dict().items()}
    for path, wi in zip(paths[1:], w[1:]):
        other = ASRModel.restore_from(path, map_location='cpu').state_dict()
        if other.keys() != avg.keys():
            raise SystemExit(f'{path}: state dict keys differ from {paths[0]}')
        for k, v in other.items():
            if v.shape != avg[k].shape:
                raise SystemExit(f'{path}: shape mismatch for {k}')
            if v.is_floating_point():
                avg[k] += v.double() * wi
        del other
    ref = base.state_dict()
    base.load_state_dict({k: (v.to(ref[k].dtype) if v.is_floating_point() else v) for k, v in avg.items()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base.save_to(str(out))
    print(json.dumps({'out': str(out), 'models': paths, 'weights': [round(x, 4) for x in w], 'tensors': len(avg)}))


if __name__ == '__main__':
    main()
