"""Replace the self-attention of a trained cache-aware FastConformer with a chunked selective
state-space mixer (Mamba-2 / SSD style), initialised from the attention weights.

Why: attention keeps a 70-frame key/value cache and its cost grows with the left context; an SSM
keeps a fixed-size state (unbounded left context, constant cost per chunk), which is what a CPU
streaming model wants. Whether it also helps WER on dysarthric speech is what the pilot measures.

Weight transfer follows "The Mamba in the Llama" (Wang et al., 2024): linear attention with a
learned decay is an SSM with C = Q, B = K, x = V, so the query/key/value/output projections of each
layer are copied into C/B/x/out. New parameters: per-head step size dt (input dependent), decay A,
skip D and an RMSNorm on the head outputs. Stage 1 (align_mixers) trains only those mixers to
reproduce each layer's attention output (layer-local, as in MOHAWK stage 2); stage 2 is the usual
end-to-end fine-tuning in p1_adapt.

Lookahead matches NeMo's chunked_limited attention: frames are grouped into chunks of R+1 frames
from frame 0, and every frame of a chunk reads the state at the END of its chunk
(y_t = C_t . h_end(chunk(t)) + D x_t), so a frame sees its whole chunk, like chunked attention, and
nothing later. R is read from the attention mask NeMo builds for the sampled context.

Streaming: the state (heads x head_dim x d_state) is packed into NeMo's existing per-layer channel
cache tensor (cache_last_channel, B x 70 x 512 = 35,840 values >= 8 x 64 x 64 = 32,768), so NeMo's
cache-aware streaming code runs unchanged; each streaming call treats its input as one chunk.

A model with converted mixers is saved as a normal .nemo plus `mamba_mixer: true` in a sidecar;
load it with load_converted(path).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def segsum(x):
    """x: (..., T) -> (..., T, T) with out[..., i, j] = sum(x[..., j+1 : i+1]) for j <= i, else -inf."""
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)
    x = x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1), 0)
    s = torch.cumsum(x, dim=-2)
    return s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), 0), -torch.inf)


class ChunkedSSMMixer(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_state=None, cache_len=70):
        super().__init__()
        self.h, self.p = n_heads, d_model // n_heads
        self.n = d_state or self.p
        self.d_model, self.cache_len = d_model, cache_len
        self.in_x = nn.Linear(d_model, d_model)               # <- V
        self.in_b = nn.Linear(d_model, self.h * self.n)       # <- K
        self.in_c = nn.Linear(d_model, self.h * self.n)       # <- Q
        self.out = nn.Linear(d_model, d_model)                # <- O
        self.in_dt = nn.Linear(d_model, self.h)
        nn.init.zeros_(self.in_dt.weight)
        dt = torch.exp(torch.rand(self.h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.in_dt.bias.data = dt + torch.log(-torch.expm1(-dt))   # inverse softplus
        self.a_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, self.h)))
        self.d = nn.Parameter(torch.zeros(self.h))
        self.norm = nn.RMSNorm(self.p, eps=1e-5) if hasattr(nn, 'RMSNorm') else None
        self.scale = self.n ** -0.5
        assert self.h * self.p * self.n <= cache_len * d_model, 'state does not fit in the channel cache'

    @classmethod
    def from_attention(cls, att, cache_len=70):
        m = cls(att.linear_q.in_features, att.h, cache_len=cache_len)
        for dst, src in ((m.in_x, att.linear_v), (m.in_b, att.linear_k), (m.in_c, att.linear_q), (m.out, att.linear_out)):
            dst.weight.data.copy_(src.weight.data)
            if src.bias is not None:
                dst.bias.data.copy_(src.bias.data)
        return m.to(att.linear_q.weight.device)

    # --- state packing into NeMo's channel cache -------------------------------------------
    def pack(self, state, like):
        flat = state.reshape(state.shape[0], -1)
        flat = F.pad(flat, (0, like.shape[1] * like.shape[2] - flat.shape[1]))
        return flat.view(like.shape).to(like.dtype)

    def unpack(self, cache):
        return cache.reshape(cache.shape[0], -1)[:, :self.h * self.p * self.n].view(
            cache.shape[0], self.h, self.p, self.n).float()

    # --- core ------------------------------------------------------------------------------
    def mix(self, u, chunk, pad=None, h0=None):
        """u: (B, T, D); chunk: frames per chunk (T if None); pad: (B, T) True at padding.
        Returns y (B, T, D) and the state after the last frame (B, h, p, n)."""
        B, T, _ = u.shape
        x = self.in_x(u).view(B, T, self.h, self.p).float()
        b = self.in_b(u).view(B, T, self.h, self.n).float()
        c = self.in_c(u).view(B, T, self.h, self.n).float() * self.scale
        dt = F.softplus(self.in_dt(u).float())                        # (B, T, h)
        if pad is not None:
            dt = dt.masked_fill(pad.unsqueeze(-1), 0.0)               # padding neither writes nor decays
        a = -torch.exp(self.a_log.float()) * dt                       # (B, T, h) log-decay per frame
        L = chunk or T
        nc = -(-T // L)
        tp = nc * L - T
        if tp:
            x, b, c = (F.pad(t, (0, 0, 0, 0, 0, tp)) for t in (x, b, c))
            a, dt = F.pad(a, (0, 0, 0, tp)), F.pad(dt, (0, 0, 0, tp))
        xs = (x * dt.unsqueeze(-1)).view(B, nc, L, self.h, self.p)
        bs = b.view(B, nc, L, self.h, self.n)
        cs = c.view(B, nc, L, self.h, self.n)
        ac = a.view(B, nc, L, self.h).permute(0, 3, 1, 2)             # (B, h, nc, L)
        acs = torch.cumsum(ac, dim=-1)
        decay_to_end = torch.exp(acs[..., -1:] - acs)                 # (B, h, nc, L)
        states = torch.einsum('bclhn,bhcl,bclhp->bchpn', bs, decay_to_end, xs)
        init = (h0 if h0 is not None else torch.zeros(B, self.h, self.p, self.n, device=u.device)).unsqueeze(1)
        states = torch.cat([init, states], dim=1)                     # (B, nc+1, h, p, n)
        decay_chunk = torch.exp(segsum(F.pad(acs[..., -1], (1, 0))))  # (B, h, nc+1, nc+1)
        ends = torch.einsum('bhzc,bchpn->bzhpn', decay_chunk, states)  # state at end of chunk z-1
        y = torch.einsum('bclhn,bchpn->bclhp', cs, ends[:, 1:])       # read the end-of-chunk state
        y = y.reshape(B, nc * L, self.h, self.p)[:, :T]
        y = y + self.d.float().view(1, 1, -1, 1) * x[:, :T]
        if self.norm is not None:
            y = self.norm(y.to(self.norm.weight.dtype))
        y = self.out(y.reshape(B, T, self.d_model).to(u.dtype))
        return y, ends[:, -1]

    def forward(self, query, key=None, value=None, mask=None, pos_emb=None, cache=None):
        if cache is not None:
            # Streaming: this call's frames form one chunk; the cache columns of the mask are ignored.
            y, h = self.mix(query, None, h0=self.unpack(cache))
            return y, self.pack(h, cache)
        pad, chunk = None, None
        if mask is not None:
            # NeMo masks are True where attention is NOT allowed. Padding rows are fully masked.
            pad = mask.all(dim=-1)
            lengths = (~pad).sum(-1)
            i = int(lengths.argmax())
            chunk = int((~mask[i, 0]).sum())                          # frame 0 sees its whole chunk
        y, _ = self.mix(query, chunk, pad)
        return y


def convert(model, verbose=True):
    """Swap every encoder layer's self_attn for a ChunkedSSMMixer initialised from it."""
    cache_len = int(model.encoder.att_context_size[0]) if model.encoder.att_context_size[0] > 0 else 70
    n = 0
    for layer in model.encoder.layers:
        if not isinstance(layer.self_attn, ChunkedSSMMixer):
            layer.self_attn = ChunkedSSMMixer.from_attention(layer.self_attn, cache_len=cache_len)
            n += 1
    model._mamba_mixer = True
    if verbose:
        extra = sum(p.numel() for l in model.encoder.layers for p in l.self_attn.parameters())
        print({'mamba_mixer_layers': n, 'mixer_params': extra}, flush=True)
    return model


def mixers(model):
    return [l.self_attn for l in model.encoder.layers]


def align_mixers(student, teacher, batches, contexts, steps, lr=1e-3, log=print):
    """Stage 1: train only the mixers so each reproduces its layer's attention output, given the
    teacher's own layer inputs (layer-local regression, no backprop through the network)."""
    import random
    params = [p for m in mixers(student) for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    teacher.eval()
    for m in mixers(student):
        m.train()
    caught = []

    def hook(mod, args, kwargs, out):
        caught.append((kwargs.get('query', args[0] if args else None), kwargs.get('mask'), out))
    hs = [l.self_attn.register_forward_hook(hook, with_kwargs=True) for l in teacher.encoder.layers]
    dev = next(student.parameters()).device
    step, it = 0, iter(batches)
    while step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(batches)
            batch = next(it)
        sig, sig_len = batch[0].to(dev), batch[1].to(dev)
        ctx = random.choice(contexts)
        teacher.encoder.set_default_att_context_size(list(ctx))
        caught.clear()
        with torch.no_grad():
            feats, flen = teacher.preprocessor(input_signal=sig, length=sig_len)
            teacher.encoder(audio_signal=feats, length=flen)
        loss, per = 0.0, []
        for m, (q, mask, target) in zip(mixers(student), caught):
            y = m(q.detach(), mask=mask)
            valid = (~mask.all(-1)).unsqueeze(-1) if mask is not None else torch.ones_like(y[..., :1], dtype=torch.bool)
            err = ((y - target.detach()) ** 2 * valid).sum() / (valid.sum() * y.shape[-1])
            ref = ((target.detach()) ** 2 * valid).sum() / (valid.sum() * y.shape[-1])
            rel = err / (ref + 1e-6)
            per.append(float(rel))
            loss = loss + rel
        opt.zero_grad(set_to_none=True)
        (loss / len(per)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 100 == 0 or step == 1:
            log({'align_step': step, 'ctx': list(ctx), 'rel_mse_mean': round(sum(per) / len(per), 4),
                 'rel_mse_first_last': [round(per[0], 4), round(per[-1], 4)]})
    for h in hs:
        h.remove()


def load_converted(path, map_location='cpu'):
    """Restore a .nemo saved after convert(): base config, swap mixers, then load all weights."""
    import tarfile
    import io
    from nemo.collections.asr.models import ASRModel
    model = ASRModel.restore_from(path, map_location=map_location, strict=False)
    convert(model, verbose=False)
    with tarfile.open(path) as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith('model_weights.ckpt'))
        state = torch.load(io.BytesIO(tf.extractfile(member).read()), map_location=map_location)
    model.load_state_dict(state, strict=True)
    return model
