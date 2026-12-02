"""Add digit tokens 0-9 to a NeMo hybrid RNN-T/CTC BPE model, keeping every trained weight.

Why: the FastConformer SentencePiece vocabulary (1,024 unigram pieces) has no digits, so the
model writes numbers as words ("six thirty pm"). SAPC references keep digits ("6 30 pm"), and
the official normalizer merges spelled numbers ("six thirty" -> "630"), so every multi-group
number costs errors. It also forced make_train_manifest to drop all 144 h of Train utterances
whose references contain digits.

How: append "0".."9" as USER_DEFINED pieces (ids 1024-1033; segmentation of all other text is
unchanged), rebuild the vocabulary with model.change_vocabulary, then copy the old rows back
into the grown prediction embedding, joint output layer and CTC head. Blank moves from 1024 to
1034. Each digit row starts as a copy of its spelled-out word ("6" <- "▁six"), so the model
initially treats them alike and fine-tuning teaches it the written form.
"""
from pathlib import Path

import torch

DIGIT_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
# Symbols the normalized SAPC references keep ('$10000', '£40000', '1.5', '50%'), each warm-started
# from its spoken word. Order matters: ids are assigned in this order after the digits.
EXTRA_SYMBOLS = [('.', 'point'), ('%', 'percent'), ('$', 'dollar'), ('£', 'pound'), ('€', 'euro'),
                 ('¢', 'cent'), ('+', 'plus')]


def _grow(old, new_rows, mapping):
    """old: [V_old+1, ...] tensor (blank last). Returns [V_new+1, ...] with rows copied per mapping."""
    out = torch.zeros((new_rows,) + tuple(old.shape[1:]), dtype=old.dtype)
    for new_i, old_i in mapping.items():
        out[new_i] = old[old_i]
    return out


def add_digit_tokens(model, workdir, symbols=True):
    from sentencepiece import sentencepiece_model_pb2 as pb

    sp = model.tokenizer.tokenizer
    proto = pb.ModelProto()
    proto.ParseFromString(sp.serialized_model_proto())
    existing = {p.piece for p in proto.pieces}
    if all(str(d) in existing for d in range(10)):
        return False  # already has digits
    old_v = len(proto.pieces)
    new_pieces = [(str(d), w) for d, w in enumerate(DIGIT_WORDS)] + (EXTRA_SYMBOLS if symbols else [])

    def warm_id(word):
        i = sp.piece_to_id('▁' + word)
        return i if i != sp.unk_id() else sp.piece_to_id('▁')  # fall back to the bare word boundary

    word_ids = [warm_id(w) for _, w in new_pieces]
    for sym, _ in new_pieces:
        piece = proto.pieces.add()
        piece.piece, piece.score, piece.type = sym, 0.0, pb.ModelProto.SentencePiece.USER_DEFINED
    n_new = len(new_pieces)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / 'tokenizer.model').write_bytes(proto.SerializeToString())
    (workdir / 'tokenizer.vocab').write_text(''.join(f'{p.piece}\t{p.score}\n' for p in proto.pieces), encoding='utf-8')
    (workdir / 'vocab.txt').write_text(''.join(f'{p.piece}\n' for p in proto.pieces), encoding='utf-8')

    # change_vocabulary rebuilds the prediction network, joint and CTC head from scratch, so keep
    # their complete state and restore it; only tensors with a vocabulary dimension grow.
    old = {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()}
           for name in ('decoder', 'joint', 'ctc_decoder')}
    device = next(model.parameters()).device
    model.change_vocabulary(new_tokenizer_dir=str(workdir), new_tokenizer_type='bpe')
    new_v = old_v + n_new
    mapping = {i: i for i in range(old_v)}           # unchanged pieces
    mapping[new_v] = old_v                            # blank moves to the end
    mapping.update({old_v + k: word_ids[k] for k in range(n_new)})  # new pieces <- spoken words
    grown = []
    for name, state in old.items():
        module = getattr(model, name)
        target = module.state_dict()
        new_state = {}
        for k, v in state.items():
            if k not in target:
                continue
            if target[k].shape == v.shape:
                new_state[k] = v
            elif v.shape[0] == old_v + 1 and target[k].shape[0] == new_v + 1:
                new_state[k] = _grow(v, new_v + 1, mapping)
                grown.append(f'{name}.{k}')
            else:
                raise ValueError(f'unexpected shape change for {name}.{k}: {tuple(v.shape)} -> {tuple(target[k].shape)}')
        missing = set(target) - set(new_state)
        if missing:
            raise ValueError(f'{name}: no saved value for {sorted(missing)[:5]}')
        module.load_state_dict(new_state)
    model.to(device)  # change_vocabulary builds the new modules on CPU
    model._digit_tokens_grown = grown
    model._added_pieces = [s for s, _ in new_pieces]
    return True


def suppress_digits(model, value=-1e4):
    """Test helper: push digit logits down so outputs must match the pre-surgery model."""
    v = model.tokenizer.vocab_size
    n = len(getattr(model, '_added_pieces', range(10)))
    with torch.no_grad():
        model.joint.joint_net[-1].bias[v - n:v] += value
        model.ctc_decoder.decoder_layers[0].bias[v - n:v] += value
