"""Build smaller Moonshine students by cutting a trained parent (Kyutai / Minitron style).

    python -m moonshine.student --parent checkpoints/moonshine_tiny_step_0008541 --design m15 \
        --out runs/students/m15_init

A cut keeps the most useful parts of the parent, so the student starts close to the
parent's function instead of from random weights:

  layers    keep the bottom and top layers (e.g. 6 -> 4 keeps layers 0, 1, 4, 5)
  heads     keep the attention heads whose outputs are largest on real audio
  FFN       keep the MLP units with the largest activations
  width     keep the residual channels with the largest activations; the encoder and
            decoder residual streams are separate, so each gets its own channel set
  vocab     factorize the (cut) embedding table with a truncated SVD: the best
            rank-r approximation, used both for input embeddings and output logits

Importance is measured on a small calibration batch of Train recordings. The student
must then be distilled to convergence before the next cut (see PLAN.md).

Students are saved as design.json + model.safetensors + processor files and loaded with
`load_model`, which also loads plain Hugging Face checkpoints such as Tiny itself.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch
from torch import nn

from .data import add_target_tokens, load_processor, make_batch, read_jsonl, resolve, to_model_device, write_json
from .designs import DESIGNS, Design


# ---------------------------------------------------------------------------
# Factorized vocabulary
# ---------------------------------------------------------------------------

class FactorizedEmbedding(nn.Module):
    """A vocab x width table stored as (vocab x rank) @ (rank x width)."""

    def __init__(self, vocab, rank, width):
        super().__init__()
        self.codes = nn.Embedding(vocab, rank)                 # one rank-r code per token
        self.expand = nn.Linear(rank, width, bias=False)       # code -> model width

    def forward(self, token_ids):
        return self.expand(self.codes(token_ids))

    def full_table(self):
        return self.codes.weight @ self.expand.weight.T       # vocab x width


class FactorizedOutputHead(nn.Module):
    """Logits tied to a FactorizedEmbedding: logits = hidden @ table.T, computed cheaply."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = [embedding]  # a list, so the shared weights are not registered twice

    def forward(self, hidden):
        embedding = self.embedding[0]
        return (hidden @ embedding.expand.weight) @ embedding.codes.weight.T


def embedding_table(model):
    """The full vocab x width input table, whether stored plainly or factorized."""
    embed = model.model.decoder.embed_tokens
    return embed.full_table() if isinstance(embed, FactorizedEmbedding) else embed.weight


# ---------------------------------------------------------------------------
# Building, saving and loading
# ---------------------------------------------------------------------------

def build_model(design):
    """A randomly initialized Moonshine model with this design's shape."""
    from transformers import MoonshineForConditionalGeneration
    config = design.hf_config()
    if design.vocab_rank:
        config.tie_word_embeddings = False  # tying is handled by FactorizedOutputHead
    model = MoonshineForConditionalGeneration(config)
    if design.vocab_rank:
        embedding = FactorizedEmbedding(design.vocab, design.vocab_rank, design.width)
        model.model.decoder.embed_tokens = embedding
        model.proj_out = FactorizedOutputHead(embedding)
    model.generation_config.decoder_start_token_id = 1
    model.generation_config.bos_token_id = 1
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 2
    model.generation_config.max_length = None
    return model


def save_student(model, design, processor, folder):
    """design.json + model.safetensors + processor files (atomic: written to .next, then renamed)."""
    import shutil
    from safetensors.torch import save_file
    folder = Path(folder)
    temp = folder.with_name(folder.name + '.next')
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    write_json(temp / 'design.json', design.to_dict())
    # proj_out.weight is never saved: with a full table it is the same tensor as the input
    # embedding (safetensors refuses shared tensors; load_model re-ties it), and with a
    # factorized table the output head has no weights of its own.
    state = {name: tensor.detach().contiguous().cpu() for name, tensor in model.state_dict().items()
             if name != 'proj_out.weight'}
    save_file(state, str(temp / 'model.safetensors'))
    processor.save_pretrained(temp)
    # config.json lets load_processor and evaluation code read the special token IDs.
    (temp / 'config.json').write_text(model.config.to_json_string())
    if folder.exists():
        shutil.rmtree(folder)
    temp.rename(folder)


def load_model(folder, dtype=torch.float32):
    """Load a student (design.json present) or any plain Hugging Face Moonshine checkpoint.

    A checkpoint whose config records `stem_strides` (see stem.py) gets them re-applied."""
    from .stem import restore_strides
    return restore_strides(_load_weights(Path(folder), dtype))


def _load_weights(folder, dtype):
    if (folder / 'moe.json').exists():
        from .moe import load_moe
        return load_moe(folder, dtype)
    if (folder / 'design.json').exists():
        from safetensors.torch import load_file
        design = Design(**json.loads((folder / 'design.json').read_text()))
        model = build_model(design)
        state = load_file(str(folder / 'model.safetensors'))
        missing, unexpected = model.load_state_dict(state, strict=False)
        # The tied output weight of a full-table model is restored by tying, so it may be "missing".
        missing = [name for name in missing if name != 'proj_out.weight']
        if missing or unexpected:
            raise RuntimeError(f'Student weights do not match its design: missing={missing}, unexpected={unexpected}')
        if not design.vocab_rank:
            model.tie_weights()
        return model.to(dtype)
    from transformers import MoonshineForConditionalGeneration
    return MoonshineForConditionalGeneration.from_pretrained(str(folder), local_files_only=True, dtype=dtype,
                                                             attn_implementation='sdpa')


def design_of(model):
    """Read a Design back from a plain Hugging Face model (vocab_rank 0)."""
    config = model.config
    head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.encoder_num_attention_heads
    return Design('parent', config.hidden_size, config.encoder_num_attention_heads, head_dim,
                  config.encoder_num_hidden_layers, config.decoder_num_hidden_layers,
                  config.intermediate_size, config.vocab_size)


# ---------------------------------------------------------------------------
# Measuring importance on real audio
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_importance(model, batch):
    """Mean absolute activations of every cuttable unit, on one teacher-forced batch.

    Returns a dict of 1-D tensors:
      encoder_residual / decoder_residual   per residual channel (input to every LayerNorm)
      stem_conv1 / stem_conv2                per channel of the convolution stem
      <layer name>.heads                     per attention head (output before o_proj)
      <layer name>.ffn                       per MLP unit (input to fc2)
    """
    scores = {}
    hooks = []

    def accumulate(key, value):
        scores[key] = scores.get(key, 0) + value.float().cpu()

    def residual_hook(stream):
        def hook(module, inputs):
            accumulate(f'{stream}_residual', inputs[0].abs().mean(dim=(0, 1)))
        return hook

    def heads_hook(key, heads, head_dim):
        def hook(module, inputs):
            x = inputs[0]  # batch x time x (heads * head_dim)
            per_head = x.reshape(*x.shape[:-1], heads, head_dim).norm(dim=-1).mean(dim=(0, 1))
            accumulate(key, per_head)
        return hook

    def ffn_hook(key):
        def hook(module, inputs):
            accumulate(key, inputs[0].abs().mean(dim=(0, 1)))
        return hook

    def conv_hook(key):
        def hook(module, inputs, output):
            accumulate(key, output.abs().mean(dim=(0, 2)))  # batch x channels x time
        return hook

    encoder, decoder = model.model.encoder, model.model.decoder
    hooks.append(encoder.conv1.register_forward_hook(conv_hook('stem_conv1')))
    hooks.append(encoder.conv2.register_forward_hook(conv_hook('stem_conv2')))
    for stream, stack in (('encoder', encoder), ('decoder', decoder)):
        for i, layer in enumerate(stack.layers):
            for module in layer.modules():
                if isinstance(module, nn.LayerNorm):
                    hooks.append(module.register_forward_pre_hook(residual_hook(stream)))
            attentions = [('self_attn', layer.self_attn)]
            if stream == 'decoder':
                attentions.append(('encoder_attn', layer.encoder_attn))
            for attn_name, attention in attentions:
                heads = attention.q_proj.out_features // attention.head_dim
                hooks.append(attention.o_proj.register_forward_pre_hook(
                    heads_hook(f'{stream}.{i}.{attn_name}.heads', heads, attention.head_dim)))
            hooks.append(layer.mlp.fc2.register_forward_pre_hook(ffn_hook(f'{stream}.{i}.ffn')))
    try:
        model.eval()
        inputs = {key: value for key, value in batch.items() if key != 'labels'}
        model(**inputs, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return scores


def top_indices(scores, count):
    """Indices of the `count` largest scores, in their original order."""
    return torch.topk(scores, count).indices.sort().values


def keep_layers(total, keep):
    """Keep the bottom and top layers: e.g. 6 -> 4 gives [0, 1, 4, 5]."""
    bottom = (keep + 1) // 2
    top = keep - bottom
    return list(range(bottom)) + list(range(total - top, total))


# ---------------------------------------------------------------------------
# The cut
# ---------------------------------------------------------------------------

@torch.no_grad()
def cut(parent, design, importance, vocab_table=None, token_frequency=None):
    """Return a new model with `design`'s shape, initialized from the parent's most important parts.

    vocab_table: required when the design changes the tokenizer. A (new vocab x parent width)
    table from tokenizer_switch.transplant_embeddings; it is cut and stored like the parent's.
    token_frequency: per-token counts on Train. With a factorized vocabulary, the SVD then
    weights each token by sqrt(count + 1), so tokens that actually occur are approximated
    best. (Measured on Tiny at rank 64: next-token agreement 22% vs 4% for plain SVD.)
    """
    parent_design = design_of(parent)
    if design.vocab != parent.config.vocab_size and vocab_table is None:
        raise ValueError('This design changes the tokenizer: pass a transplanted vocab_table (--tokenizer).')
    if design.head_dim != parent_design.head_dim:
        raise NotImplementedError('Head size changes are not supported by the cut; keep head_dim.')
    child = build_model(design)

    encoder_keep = top_indices(importance['encoder_residual'], design.width)
    decoder_keep = top_indices(importance['decoder_residual'], design.width)
    head_dim = design.head_dim

    def head_rows(heads):
        """Rows of q/k/v (columns of o_proj) belonging to the kept heads."""
        return torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim) for h in heads.tolist()])

    def copy_linear(target, source, rows=None, cols=None):
        weight = source.weight
        if rows is not None:
            weight = weight[rows]
        if cols is not None:
            weight = weight[:, cols]
        target.weight.copy_(weight)
        if source.bias is not None:
            target.bias.copy_(source.bias if rows is None else source.bias[rows])

    def copy_attention(target, source, scores, query_cols, key_value_cols, output_rows):
        kept = top_indices(scores, design.heads)
        rows = head_rows(kept)
        copy_linear(target.q_proj, source.q_proj, rows, query_cols)
        copy_linear(target.k_proj, source.k_proj, rows, key_value_cols)
        copy_linear(target.v_proj, source.v_proj, rows, key_value_cols)
        copy_linear(target.o_proj, source.o_proj, output_rows, rows)

    # --- Encoder stem: conv1 -> groupnorm -> conv2 -> conv3 (writes the encoder residual).
    p_enc, c_enc = parent.model.encoder, child.model.encoder
    conv1_keep = top_indices(importance['stem_conv1'], design.width)
    conv2_keep = top_indices(importance['stem_conv2'], 2 * design.width)
    c_enc.conv1.weight.copy_(p_enc.conv1.weight[conv1_keep])
    c_enc.groupnorm.weight.copy_(p_enc.groupnorm.weight[conv1_keep])
    c_enc.groupnorm.bias.copy_(p_enc.groupnorm.bias[conv1_keep])
    c_enc.conv2.weight.copy_(p_enc.conv2.weight[conv2_keep][:, conv1_keep])
    c_enc.conv2.bias.copy_(p_enc.conv2.bias[conv2_keep])
    c_enc.conv3.weight.copy_(p_enc.conv3.weight[encoder_keep][:, conv2_keep])
    c_enc.conv3.bias.copy_(p_enc.conv3.bias[encoder_keep])

    # --- Encoder layers.
    for child_index, parent_index in enumerate(keep_layers(len(p_enc.layers), design.encoder_layers)):
        src, dst = p_enc.layers[parent_index], c_enc.layers[child_index]
        dst.input_layernorm.weight.copy_(src.input_layernorm.weight[encoder_keep])
        dst.post_attention_layernorm.weight.copy_(src.post_attention_layernorm.weight[encoder_keep])
        copy_attention(dst.self_attn, src.self_attn, importance[f'encoder.{parent_index}.self_attn.heads'],
                       encoder_keep, encoder_keep, encoder_keep)
        units = top_indices(importance[f'encoder.{parent_index}.ffn'], design.ffn)
        copy_linear(dst.mlp.fc1, src.mlp.fc1, units, encoder_keep)
        copy_linear(dst.mlp.fc2, src.mlp.fc2, encoder_keep, units)
    c_enc.layer_norm.weight.copy_(p_enc.layer_norm.weight[encoder_keep])

    # --- Decoder layers. Cross-attention keys/values read the encoder stream.
    p_dec, c_dec = parent.model.decoder, child.model.decoder
    parent_ffn = p_dec.layers[0].mlp.fc2.in_features
    for child_index, parent_index in enumerate(keep_layers(len(p_dec.layers), design.decoder_layers)):
        src, dst = p_dec.layers[parent_index], c_dec.layers[child_index]
        for norm in ('input_layernorm', 'post_attention_layernorm', 'final_layernorm'):
            getattr(dst, norm).weight.copy_(getattr(src, norm).weight[decoder_keep])
        copy_attention(dst.self_attn, src.self_attn, importance[f'decoder.{parent_index}.self_attn.heads'],
                       decoder_keep, decoder_keep, decoder_keep)
        copy_attention(dst.encoder_attn, src.encoder_attn, importance[f'decoder.{parent_index}.encoder_attn.heads'],
                       decoder_keep, encoder_keep, decoder_keep)
        # Gated MLP: fc1 outputs [value units | gate units]; keep the same units in both halves.
        units = top_indices(importance[f'decoder.{parent_index}.ffn'], design.ffn)
        copy_linear(dst.mlp.fc1, src.mlp.fc1, torch.cat([units, units + parent_ffn]), decoder_keep)
        copy_linear(dst.mlp.fc2, src.mlp.fc2, decoder_keep, units)
    c_dec.norm.weight.copy_(p_dec.norm.weight[decoder_keep])

    # --- Vocabulary: cut the table's columns, then factorize (or copy) it.
    full_table = vocab_table if vocab_table is not None else embedding_table(parent)
    table = full_table[:, decoder_keep].float()
    if design.vocab_rank:
        weights = torch.ones(len(table), 1)
        if token_frequency is not None:
            weights = (token_frequency.float() + 1).sqrt()[:, None]
        u, s, vh = torch.linalg.svd(table * weights, full_matrices=False)
        rank = design.vocab_rank
        c_dec.embed_tokens.codes.weight.copy_((u[:, :rank] * s[:rank]) / weights)
        c_dec.embed_tokens.expand.weight.copy_(vh[:rank].T)
        kept_energy = float((s[:rank] ** 2).sum() / (s ** 2).sum())
    else:
        c_dec.embed_tokens.weight.copy_(table)
        child.tie_weights()
        kept_energy = 1.0
    return child, {'encoder_channels_kept': design.width, 'decoder_channels_kept': design.width,
                   'vocab_svd_energy_kept': kept_energy}


def train_token_frequency(processor, manifest, vocab):
    """Counts of each token ID in the Train targets (plus one EOS per target)."""
    rows = read_jsonl(manifest)
    counts = torch.zeros(vocab)
    for start in range(0, len(rows), 20000):
        texts = [row['target'] for row in rows[start:start + 20000]]
        ids = [t for target in processor.tokenizer(texts, add_special_tokens=False)['input_ids'] for t in target]
        counts += torch.bincount(torch.tensor(ids), minlength=vocab).float()
    counts[processor.tokenizer.eos_token_id] = len(rows)
    return counts


def calibration_batch(processor, manifest, count=64, seed=0):
    """A fixed batch of short Train recordings (3-8 s) for measuring importance."""
    import random
    rows = [row for row in read_jsonl(manifest) if 3 <= row['duration'] <= 8]
    rows = random.Random(seed).sample(rows, count)
    add_target_tokens(rows, processor.tokenizer)
    with ThreadPoolExecutor(8) as readers:
        return to_model_device(make_batch(processor, rows, readers), 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--design', required=True, choices=sorted(DESIGNS))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('manifests/train.jsonl'))
    parser.add_argument('--calibration-recordings', type=int, default=64)
    parser.add_argument('--random-init', action='store_true',
                        help='cold-start control: same design and tokenizer, but random weights (no cut)')
    parser.add_argument('--tokenizer', type=Path, default=None,
                        help='new tokenizer folder (tokenizer_switch.py) when the design changes the vocabulary')
    args = parser.parse_args()

    parent_dir = resolve(args.parent)
    parent = load_model(parent_dir)
    processor = load_processor(parent_dir)
    batch = calibration_batch(processor, resolve(args.manifest), args.calibration_recordings)
    importance = measure_importance(parent, batch)
    design = DESIGNS[args.design]
    vocab_table = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        from .tokenizer_switch import transplant_embeddings
        new_tokenizer = AutoTokenizer.from_pretrained(str(resolve(args.tokenizer)))
        if len(new_tokenizer) != design.vocab:
            raise ValueError(f'Tokenizer has {len(new_tokenizer)} tokens; design {design.name} expects {design.vocab}')
        vocab_table = transplant_embeddings(embedding_table(parent), processor.tokenizer, new_tokenizer)
        # The student keeps the parent's audio feature extractor and gets the new tokenizer.
        processor = type(processor)(feature_extractor=processor.feature_extractor, tokenizer=new_tokenizer)
    if args.random_init:
        torch.manual_seed(0)
        child, report = build_model(design), {'initialization': 'random (cold-start control)'}
    else:
        frequency = None
        if design.vocab_rank:
            frequency = train_token_frequency(processor, resolve(args.manifest), design.vocab)
        child, report = cut(parent, design, importance, vocab_table, frequency)

    parameters = sum(p.numel() for p in child.parameters())
    save_student(child, design, processor, resolve(args.out))
    report = {'parent': str(parent_dir), 'design': design.to_dict(), 'parameters': parameters, **report}
    write_json(resolve(args.out) / 'cut_report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
