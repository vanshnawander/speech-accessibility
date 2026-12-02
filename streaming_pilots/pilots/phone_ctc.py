"""Auxiliary phoneme CTC on an intermediate encoder layer (training only).

Dysarthric recognition errors are mostly phoneme-level substitutions; this adds a phonetic
training signal (as in intermediate CTC / phoneme multi-task learning) without changing the
deployed model: the head is removed before the model is saved, output stays greedy BPE.

Targets come from the batch's own BPE transcript: ids -> text -> words -> phonemes via a fixed
lexicon (data/phone_lexicon.json, CMUdict + g2p_en, 39 ARPAbet phonemes, no stress), so no
dataloader change is needed. Words missing from the lexicon are skipped.
"""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhoneHead(nn.Module):
    def __init__(self, d_model, n_phones):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, n_phones + 1)   # last index = blank

    def forward(self, x):
        return self.proj(self.norm(x))


def attach(model, lexicon_path, layer, weight):
    data = json.load(open(lexicon_path))
    phones = {p: i for i, p in enumerate(data['phones'])}
    lex = {w: [phones[p] for p in ph] for w, ph in data['lexicon'].items()}
    blank = len(phones)
    d_model = model.cfg.encoder.d_model
    model.phone_head = PhoneHead(d_model, len(phones))
    store = {}

    def layer_hook(mod, inp, out):
        if model.training:
            store['h'] = out[0] if isinstance(out, tuple) else out

    def enc_hook(mod, inp, out):
        if model.training and isinstance(out, tuple) and len(out) >= 2:
            store['len'] = out[1]
    model.encoder.layers[layer].register_forward_hook(layer_hook)
    model.encoder.register_forward_hook(enc_hook)
    orig = model.training_step
    stats = {'n': 0, 'sum': 0.0}

    def targets(tokens, tlen):
        seqs = []
        for row, n in zip(tokens.tolist(), tlen.tolist()):
            text = model.tokenizer.ids_to_text(row[:n])
            seq = [p for w in text.lower().split() for p in lex.get(w, [])]
            seqs.append(seq)
        return seqs

    def training_step(batch, batch_idx=0):
        store.clear()
        out = orig(batch, batch_idx)
        if out is None or 'h' not in store or 'len' not in store:
            return out
        h, hl = store['h'], store['len']
        seqs = targets(batch[2], batch[3])
        keep = [i for i, s in enumerate(seqs) if s and len(s) <= int(hl[i])]
        if not keep:
            return out
        logp = F.log_softmax(model.phone_head(h[keep]).float(), dim=-1).transpose(0, 1)
        tgt = torch.tensor([p for i in keep for p in seqs[i]], device=h.device)
        tl = torch.tensor([len(seqs[i]) for i in keep], device=h.device)
        aux = F.ctc_loss(logp, tgt, hl[keep], tl, blank=blank, zero_infinity=True)
        loss = out['loss'] if isinstance(out, dict) else out
        loss = loss + weight * aux
        stats['n'] += 1
        stats['sum'] += float(aux.detach())
        try:
            model.log('train_phone_ctc', aux.detach(), on_step=True, prog_bar=False)
        except Exception:  # noqa: BLE001 - logging must not break training
            pass
        if isinstance(out, dict):
            out['loss'] = loss
            return out
        return loss
    model.training_step = training_step
    print(json.dumps({'phone_ctc': {'layer': layer, 'weight': weight, 'phones': len(phones),
                                    'lexicon_words': len(lex)}}), flush=True)
    return stats


def detach(model):
    """Remove the training-only head so the saved .nemo restores with plain restore_from."""
    if hasattr(model, 'phone_head'):
        del model.phone_head
