"""Upcycle a trained Moonshine model into a top-1 mixture of experts (MoE), Switch-Transformer style.

    python -m moonshine.moe --parent runs/rl_tiny_v1/checkpoints/step_0004446 --experts 4 \
        --out runs/students/tiny_moe4_init

Every feed-forward block (encoder and decoder) is replaced by E copies of itself plus a router
that sends each token to exactly one copy. Because the copies start identical, the upcycled
model computes exactly what the parent computes, whichever expert a token is routed to: it
starts at the parent's WER and the experts only diverge as training routes different tokens
to different copies. One expert per token keeps the per-token compute of the dense model; the
parameter count grows by (E - 1) x the feed-forward parameters.

Router details (Switch Transformer, Fedus et al. 2022):
  - logits = router(x) in FP32; the expert is the argmax; during training the router input is
    multiplied by uniform noise in [1 - jitter, 1 + jitter] so that near-ties are explored.
  - The expert output is multiplied by gate / stop_gradient(gate), where gate is the softmax
    probability of the chosen expert. The value is exactly 1 (so the parent's function is
    preserved), while the gradient with respect to the router is the usual Switch gradient.
  - Load-balancing loss per layer: E * sum_e f_e * P_e, with f_e the fraction of tokens sent
    to expert e and P_e the mean router probability of e. The trainer adds `aux_weight` times
    the sum over layers to the training loss (0.01 in the Switch paper).

Checkpoints: config.json + moe.json + model.safetensors + processor files; `load_model` in
student.py loads them (moe.json present) next to plain checkpoints and students.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil

import torch
from torch import nn

from .data import write_json


class MoEMLP(nn.Module):
    """E copies of one Moonshine MLP behind a top-1 router."""

    def __init__(self, mlp, experts, jitter=0.01):
        super().__init__()
        hidden = mlp.fc1.in_features
        self.experts = nn.ModuleList([copy.deepcopy(mlp) for _ in range(experts)])
        self.router = nn.Linear(hidden, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.jitter = jitter
        self.aux = None     # load-balancing loss of the last forward (FP32 scalar with a gradient)
        self.counts = None  # tokens routed to each expert in the last forward

    def forward(self, hidden_states):
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        router_input = flat
        if self.training and self.jitter:
            router_input = flat * torch.empty_like(flat).uniform_(1 - self.jitter, 1 + self.jitter)
        with torch.autocast(device_type=flat.device.type, enabled=False):
            logits = nn.functional.linear(router_input.float(), self.router.weight.float())
            probs = logits.softmax(dim=-1)
        chosen = probs.argmax(dim=-1)
        gate = probs.gather(1, chosen[:, None]).squeeze(1)
        scale = gate / gate.detach()  # exactly 1 in value; carries the router gradient
        output = None
        counts = torch.bincount(chosen, minlength=len(self.experts))
        for index, expert in enumerate(self.experts):
            positions = (chosen == index).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            y = expert(flat[positions])
            if output is None:
                output = torch.zeros(flat.shape, dtype=y.dtype, device=flat.device)
            output.index_copy_(0, positions, y * scale[positions].to(y.dtype)[:, None])
        fraction = counts.to(probs.dtype) / max(1, flat.shape[0])
        self.aux = len(self.experts) * (fraction * probs.mean(dim=0)).sum()
        self.counts = counts.detach()
        return output.reshape(shape)


def upcycle(model, experts, jitter=0.01):
    """Replace every encoder and decoder MLP of a Moonshine model by an MoEMLP of identical copies."""
    for stack in (model.model.encoder, model.model.decoder):
        for layer in stack.layers:
            layer.mlp = MoEMLP(layer.mlp, experts, jitter)
    return model


def moe_modules(model):
    return [module for module in model.modules() if isinstance(module, MoEMLP)]


def router_parameters(model):
    return [p for module in moe_modules(model) for p in module.router.parameters()]


def routing_summary(model):
    """Mean over layers of the largest expert share in the last forward (1/E when perfectly balanced)."""
    modules = [m for m in moe_modules(model) if m.counts is not None]
    if not modules:
        return {}
    shares = torch.stack([m.counts.float() / max(1, int(m.counts.sum())) for m in modules])
    return {'router_max_share': round(float(shares.max(dim=1).values.mean()), 3),
            'router_min_share': round(float(shares.min(dim=1).values.mean()), 3)}


def save_moe(model, spec, processor, folder):
    """config.json + moe.json + model.safetensors + processor files (atomic: written to .next, then renamed)."""
    from safetensors.torch import save_file
    folder = Path(folder)
    temp = folder.with_name(folder.name + '.next')
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    write_json(temp / 'moe.json', spec)
    # proj_out.weight is the same tensor as the input embedding (tied); safetensors refuses shared
    # tensors, so it is left out and re-tied by load_moe.
    state = {name: tensor.detach().contiguous().cpu() for name, tensor in model.state_dict().items()
             if name != 'proj_out.weight'}
    save_file(state, str(temp / 'model.safetensors'))
    processor.save_pretrained(temp)
    (temp / 'config.json').write_text(model.config.to_json_string())
    if folder.exists():
        shutil.rmtree(folder)
    temp.rename(folder)


def load_moe(folder, dtype=torch.float32):
    """Rebuild the MoE structure from moe.json and load the weights."""
    from safetensors.torch import load_file
    from transformers import MoonshineConfig, MoonshineForConditionalGeneration
    folder = Path(folder)
    spec = json.loads((folder / 'moe.json').read_text())
    config = MoonshineConfig.from_json_file(str(folder / 'config.json'))
    config._attn_implementation = 'sdpa'
    model = MoonshineForConditionalGeneration(config)
    upcycle(model, spec['experts'], spec.get('jitter', 0.01))
    state = load_file(str(folder / 'model.safetensors'))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [name for name in missing if name != 'proj_out.weight']
    if missing or unexpected:
        raise RuntimeError(f'MoE weights do not match moe.json: missing={missing}, unexpected={unexpected}')
    model.tie_weights()
    model.generation_config.decoder_start_token_id = config.decoder_start_token_id
    model.generation_config.bos_token_id = config.bos_token_id
    model.generation_config.eos_token_id = config.eos_token_id
    model.generation_config.pad_token_id = config.pad_token_id
    model.generation_config.max_length = None
    return model.to(dtype)


def parameter_count(model):
    return sum(p.numel() for name, p in model.named_parameters() if name != 'proj_out.weight')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parent', type=Path, required=True, help='a trained plain Moonshine checkpoint')
    parser.add_argument('--experts', type=int, default=4)
    parser.add_argument('--jitter', type=float, default=0.01)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from .data import load_processor, resolve, sha256
    from .student import load_model
    parent = resolve(args.parent)
    model = load_model(parent)
    if moe_modules(model):
        raise SystemExit('The parent is already a mixture of experts')
    dense = parameter_count(model)
    upcycle(model, args.experts, args.jitter)
    spec = {'experts': args.experts, 'jitter': args.jitter, 'parent': str(args.parent),
            'parent_sha256': sha256(parent / 'model.safetensors'),
            'dense_parameters': dense, 'parameters': parameter_count(model)}
    save_moe(model, spec, load_processor(parent), resolve(args.out))
    print(json.dumps(spec, indent=2))


if __name__ == '__main__':
    main()
