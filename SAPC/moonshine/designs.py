"""The student size ladder: Moonshine-family models from 27M down to about 1M.

    python -m moonshine.designs          # exact parameter table for every design

Design rules, from Kyutai's "tiny TTS was 10x too big" post and our own failures:
  - Every student is cut down from the previous, bigger, trained model and then
    distilled to convergence (see student.py). Nothing is trained from scratch at its
    final size; our from-scratch 1-5M CTC models reached 53-68% WER.
  - Cut gradually: depth (keep the bottom and top layers), width (keep the most
    important residual channels), whole attention heads, FFN units.
  - The 32,768-token vocabulary table is 9.4M of Tiny's 27.1M. Down to ~10M it is
    factorized at low rank (V x r + r x width, initialized by SVD), so teacher-student
    token distillation stays exact. Below that the ladder switches once to a small
    tokenizer, because even a rank-64 table of 32,768 tokens costs 2.1M. The switch is its
    own rung (m10 -> m10v: same body, new vocabulary), and every smaller rung shares that
    1,024-token tokenizer, so exact token-level distillation works again below it.
  - Attention heads keep Tiny's trained size (36) on every rung, because rotary position
    embeddings act on fixed dimensions within each head. Width shrinks by dropping whole
    heads. Moonshine's config accepts a separate `head_dim`, so model width and attention
    width (heads x 36) need not be equal.

Two Moonshine (transformers) limitations shape the designs:
  - Grouped-query attention is broken: the query is reshaped with the key/value head
    count. So kv heads = query heads (Kyutai's 8 -> 2 KV-head cut is not available
    without patching the model).
  - One `intermediate_size` serves both encoder and decoder MLPs, so they share an FFN
    size. (The decoder MLP is gated: 3 matrices instead of 2.)

Parameter counts are exact: each design is instantiated as a real Moonshine model on the
"meta" device (shapes only) and counted, then the factorized-vocabulary size is applied.
The `tiny` row reproduces the real model's 27,092,736 parameters.
"""
from dataclasses import asdict, dataclass

TINY_VOCAB = 32768
SMALL_VOCAB = 1024  # byte-level BPE from tokenizer_switch.py, shared by every rung from m10v down


@dataclass(frozen=True)
class Design:
    name: str
    width: int              # residual stream width (hidden_size)
    heads: int              # attention heads
    head_dim: int           # size of each head; attention width = heads x head_dim
    encoder_layers: int
    decoder_layers: int
    ffn: int                # MLP hidden size, shared by encoder (GELU) and decoder (gated SiLU)
    vocab: int = TINY_VOCAB  # tokenizer size
    vocab_rank: int = 0     # 0 = full width x vocab table; >0 = factorized at this rank
    cut_from: str = ''      # the trained model this design is cut from
    notes: str = ''

    def hf_config(self):
        """A transformers MoonshineConfig for this shape, with Tiny's special tokens.

        With vocab_rank > 0, the stock model still has a full table; student.py swaps it
        for the factorized one.
        """
        from transformers import MoonshineConfig
        config = MoonshineConfig(
            vocab_size=self.vocab, hidden_size=self.width, intermediate_size=self.ffn,
            encoder_num_hidden_layers=self.encoder_layers, decoder_num_hidden_layers=self.decoder_layers,
            encoder_num_attention_heads=self.heads, decoder_num_attention_heads=self.heads,
            encoder_num_key_value_heads=self.heads, decoder_num_key_value_heads=self.heads,
            bos_token_id=1, eos_token_id=2, pad_token_id=2, decoder_start_token_id=1,
            max_position_embeddings=194, tie_word_embeddings=True,
            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.9})
        config.head_dim = self.head_dim
        return config

    def to_dict(self):
        return asdict(self)


# Tiny is the reference point. The rungs below are the starting plan; exact shapes will
# be tuned by experiment (for example, whether depth or width is cheaper to lose).
LADDER = [
    Design('tiny', 288, 8, 36, 6, 6, 1152,
           notes='released Moonshine Tiny; 18.75% Dev-1000 at step 8541'),
    # Gradual path (added after m15 = three cuts at once reached only 38.4% WER):
    # one change per rung, each distilled before the next.
    Design('m24', 288, 8, 36, 6, 4, 1152, cut_from='tiny',
           notes='gradual step 1: only decoder 6->4 layers (keep bottom+top); full vocabulary'),
    Design('m19', 288, 8, 36, 6, 4, 1152, vocab_rank=128, cut_from='m24',
           notes='gradual step 2: only the vocabulary, factorized at rank 128 (frequency-weighted SVD)'),
    # Small-tokenizer path (m19-style vocabulary factorization was the main damage in m15):
    # switch the vocabulary once on the trained m24 body, then cut the body with exact
    # token-level distillation from m15s.
    Design('m15s', 288, 8, 36, 6, 4, 1152, vocab=SMALL_VOCAB, cut_from='m24',
           notes='m24 body unchanged; vocabulary switched to 1,024 BPE tokens (transplanted embeddings)'),
    Design('m10s', 256, 7, 36, 6, 4, 896, vocab=SMALL_VOCAB, cut_from='m15s',
           notes='width 288->256, heads 8->7, FFN 1152->896, layers kept; teacher m15s'),
    Design('m5s', 192, 5, 36, 5, 3, 576, vocab=SMALL_VOCAB, cut_from='m15s',
           notes='width 192, heads 5, 5+3 layers, FFN 576; teacher m15s'),
    # Gradual local path from the trained m10s (m5s cut directly from m15s2 changed every axis at
    # once and stalled at ~86% WER): one or two axes per rung, each distilled before the next.
    Design('m7g', 224, 6, 36, 6, 4, 704, vocab=SMALL_VOCAB, cut_from='m10s',
           notes='width 256->224, heads 7->6, FFN 896->704; layers kept'),
    Design('m5g', 192, 5, 36, 6, 4, 576, vocab=SMALL_VOCAB, cut_from='m7g',
           notes='width 224->192, heads 6->5, FFN 704->576; layers kept'),
    Design('m3g', 192, 5, 36, 4, 3, 576, vocab=SMALL_VOCAB, cut_from='m5g',
           notes='depth only: encoder 6->4, decoder 4->3 (keep bottom+top)'),
    Design('m2s', 144, 4, 36, 4, 2, 384, vocab=SMALL_VOCAB, cut_from='m3g',
           notes='width 192->144, heads 5->4, decoder 3->2, FFN 384; trained locally'),
    Design('m1s', 112, 3, 36, 4, 2, 256, vocab=SMALL_VOCAB, cut_from='m2s',
           notes='width 112, heads 3, 4+2 layers, FFN 256; teacher m15s2; trained locally'),
    Design('m15', 288, 8, 36, 6, 4, 960, vocab_rank=64, cut_from='tiny',
           notes='decoder 6->4 layers (keep bottom+top), FFN 1152->960, rank-64 vocabulary'),
    Design('m10', 240, 6, 36, 5, 4, 768, vocab_rank=64, cut_from='m15',
           notes='width 288->240, heads 8->6, encoder 6->5 layers, FFN 960->768'),
    Design('m10v', 240, 6, 36, 5, 4, 768, vocab=SMALL_VOCAB, cut_from='m10',
           notes='same body as m10; switch to the 1,024-token tokenizer (transplanted embeddings)'),
    Design('m5', 192, 5, 36, 5, 3, 576, vocab=SMALL_VOCAB, cut_from='m10v',
           notes='width 240->192, heads 6->5, decoder 4->3 layers, FFN 768->576'),
    Design('m2', 144, 4, 36, 4, 2, 384, vocab=SMALL_VOCAB, cut_from='m5',
           notes='width 144, heads 4, 4+2 layers, FFN 384'),
    Design('m1', 112, 3, 36, 4, 2, 256, vocab=SMALL_VOCAB, cut_from='m2',
           notes='width 112, heads 3, 4+2 layers, FFN 256. Backup: CTC head on the m2 encoder (Indra-style)'),
]
DESIGNS = {design.name: design for design in LADDER}


def count_parameters(design):
    """Exact parameter count, split into stem / encoder / decoder / vocabulary."""
    import torch
    from transformers import MoonshineForConditionalGeneration
    with torch.device('meta'):
        model = MoonshineForConditionalGeneration(design.hf_config())

    parts = {'stem': 0, 'encoder': 0, 'decoder': 0, 'vocab': 0}
    for name, p in model.named_parameters():
        if 'embed_tokens' in name:
            parts['vocab'] += p.numel()
        elif 'conv' in name or 'groupnorm' in name:
            parts['stem'] += p.numel()
        elif name.startswith('model.encoder'):
            parts['encoder'] += p.numel()
        else:
            parts['decoder'] += p.numel()
    if design.vocab_rank:
        parts['vocab'] = design.vocab * design.vocab_rank + design.vocab_rank * design.width
    parts['total'] = sum(parts.values())
    return parts


def main():
    header = (f'{"name":<5} {"total":>7} {"vocab":>6} {"dec":>6} {"enc":>6} {"stem":>5}  '
              f'{"width":>5} {"heads":>9} {"layers":>6} {"ffn":>5} {"vocab x dim":>11}  notes')
    print(header)
    for design in LADDER:
        p = count_parameters(design)
        m = {k: f'{v / 1e6:.2f}M' for k, v in p.items()}
        print(f'{design.name:<5} {m["total"]:>7} {m["vocab"]:>6} {m["decoder"]:>6} {m["encoder"]:>6} '
              f'{m["stem"]:>5}  {design.width:>5} {f"{design.heads}x{design.head_dim}":>9} '
              f'{f"{design.encoder_layers}+{design.decoder_layers}":>6} {design.ffn:>5} '
              f'{f"{design.vocab}x{design.vocab_rank or design.width}":>11}  {design.notes}')


if __name__ == '__main__':
    main()
