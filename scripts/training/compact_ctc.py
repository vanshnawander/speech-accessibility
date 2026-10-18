"""Causal Conformer-CTC with bounded incremental state for CPU streaming.

No utterance normalization, future attention, autoregressive text decoder, or
growing-prefix inference. Whole-sequence training and incremental inference use
the same computation. Frame stacking replaces costly convolutional subsampling.
"""
from dataclasses import asdict, dataclass
import math
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    width: int = 192
    layers: int = 6
    heads: int = 4
    expansion: int = 4
    kernel: int = 15
    left_context: int = 64
    stack: int = 4
    mels: int = 80
    dropout: float = 0.1


class TextCodec:
    """English characters, explicit word spaces, CTC blank=0; no EOS."""
    symbols = ["<blank>", " ", "'", *list("abcdefghijklmnopqrstuvwxyz0123456789")]

    @staticmethod
    def normalize(text):
        text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
        text = "".join(c for c in text if not unicodedata.combining(c))
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text)).strip()

    def encode(self, text):
        table = {s: i for i, s in enumerate(self.symbols)}
        return [table[c] for c in self.normalize(text)]

    def decode(self, ids):
        result, previous = [], 0
        for token in ids:
            token = int(token)
            if token and token != previous:
                result.append(self.symbols[token])
            previous = token
        return "".join(result).strip()


class Frontend(nn.Module):
    """25 ms windows, 10 ms hop; fixed log-mel scaling, no future normalization."""
    def __init__(self, mels=80):
        super().__init__()
        from torchaudio.functional import melscale_fbanks
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("mel", melscale_fbanks(257, 0, 8000, mels, 16000,
                                                   norm="slaney", mel_scale="slaney"))

    def frames(self, waveform):
        if waveform.numel() < 400:
            return waveform.new_empty((0, self.mel.shape[1]))
        frames = waveform.unfold(0, 400, 160) * self.window
        power = torch.fft.rfft(frames, n=512).abs().square()
        return (power @ self.mel).clamp_min(1e-10).log()

    def forward(self, waveform):
        # Exactly ceil(samples/hop) frames, completed with zeros only at EOS.
        count = (waveform.numel() + 159) // 160
        if not count:
            return waveform.new_empty((0, self.mel.shape[1]))
        return self.frames(F.pad(waveform, (0, (count - 1) * 160 + 400 - waveform.numel())))


def feed_forward(width, expansion, dropout):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * expansion),
                         nn.SiLU(), nn.Dropout(dropout),
                         nn.Linear(width * expansion, width), nn.Dropout(dropout))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config
        self.c = c
        self.ff1 = feed_forward(c.width, c.expansion, c.dropout)
        self.ff2 = feed_forward(c.width, c.expansion, c.dropout)
        self.att_norm = nn.LayerNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.att_out = nn.Linear(c.width, c.width)
        self.conv_norm = nn.LayerNorm(c.width)
        self.conv_in = nn.Linear(c.width, 2 * c.width)
        self.depthwise = nn.Conv1d(c.width, c.width, c.kernel, groups=c.width)
        self.depth_norm = nn.LayerNorm(c.width)
        self.conv_out = nn.Linear(c.width, c.width)
        self.final_norm = nn.LayerNorm(c.width)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, state=None, offset=0, lengths=None):
        c = self.c
        x = x + 0.5 * self.ff1(x)
        b, t, d = x.shape
        q, k, v = self.qkv(self.att_norm(x)).reshape(b, t, 3, c.heads, d // c.heads).permute(2, 0, 3, 1, 4).unbind(0)
        cached = 0
        if state is not None:
            cached = state[0].shape[2]
            k = torch.cat((state[0], k), dim=2)
            v = torch.cat((state[1], v), dim=2)
        qpos = torch.arange(t, device=x.device) + cached
        kpos = torch.arange(k.shape[2], device=x.device)
        allowed = ((kpos[None, :] <= qpos[:, None]) &
                   (kpos[None, :] >= qpos[:, None] - c.left_context))[None, None]
        if lengths is not None:
            allowed = allowed & (kpos[None, None, None, :] < lengths[:, None, None, None])
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                             dropout_p=c.dropout if self.training else 0.0)
        x = x + self.drop(self.att_out(att.transpose(1, 2).reshape(b, t, d)))
        conv = F.glu(self.conv_in(self.conv_norm(x)), dim=-1).transpose(1, 2)
        tail = conv.new_zeros(b, d, c.kernel - 1) if state is None else state[2]
        conv = torch.cat((tail, conv), dim=2)
        next_tail = conv[:, :, -(c.kernel - 1):]
        y = self.depthwise(conv).transpose(1, 2)
        x = x + self.drop(self.conv_out(F.silu(self.depth_norm(y))))
        x = self.final_norm(x + 0.5 * self.ff2(x))
        return x, (k[:, :, -c.left_context:], v[:, :, -c.left_context:], next_tail)


class CompactCTC(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        if (c.width % c.heads or c.width % 2 or c.kernel < 2 or c.left_context < 1
                or c.stack < 1 or c.layers < 1):
            raise ValueError("Invalid causal Conformer configuration")
        self.frontend = Frontend(c.mels)
        self.input_norm = nn.LayerNorm(c.mels)
        self.projection = nn.Linear(c.mels * c.stack, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.head = nn.Linear(c.width, len(TextCodec.symbols))

    def encode_stacks(self, stacks, states=None, offset=0, lengths=None):
        x = self.projection(stacks)
        positions = torch.arange(offset, offset + x.shape[1], device=x.device).float()
        rates = torch.exp(torch.arange(0, x.shape[2], 2, device=x.device).float() *
                          (-math.log(10000.0) / x.shape[2]))
        angle = positions[:, None] * rates
        pe = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)
        x = x + pe.to(x.dtype)
        next_states = []
        for i, block in enumerate(self.blocks):
            x, state = block(x, states[i] if states else None, offset, lengths)
            next_states.append(state)
        return self.head(x), next_states

    def forward(self, features, lengths, augment=False):
        c = self.config
        x = features
        if augment and self.training:
            # Vectorized masks avoid per-record CUDA synchronizations.
            b = x.shape[0]
            maximum = (lengths // 10).clamp(min=1, max=20)
            widths = (torch.rand(b, device=x.device) * (maximum + 1)).long()
            starts = (torch.rand(b, device=x.device) * (lengths - widths + 1)).long()
            time = torch.arange(x.shape[1], device=x.device)[None, :]
            time_mask = (time >= starts[:, None]) & (time < (starts + widths)[:, None])
            widths = torch.randint(9, (b,), device=x.device)
            starts = (torch.rand(b, device=x.device) * (c.mels - widths + 1)).long()
            freq = torch.arange(c.mels, device=x.device)[None, :]
            freq_mask = (freq >= starts[:, None]) & (freq < (starts + widths)[:, None])
            x = x.masked_fill(time_mask[:, :, None] | freq_mask[:, None, :], 0)
        x = self.input_norm(x)
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        x = x.masked_fill(~valid[:, :, None], 0)
        pad = (-x.shape[1]) % c.stack
        x = F.pad(x, (0, 0, 0, pad)).reshape(x.shape[0], -1, c.stack * c.mels)
        output_lengths = (lengths + c.stack - 1) // c.stack
        logits, _ = self.encode_stacks(x, lengths=output_lengths)
        return logits, output_lengths

    def stream(self):
        if self.training:
            raise RuntimeError("Streaming inference requires eval()")
        return Stream(self)


class Stream:
    """One utterance's feature, stack, attention and convolution caches."""
    def __init__(self, model):
        self.model = model
        device = next(model.parameters()).device
        self.audio = torch.empty(0, device=device)
        self.pending = torch.empty(0, model.config.mels, device=device)
        self.states = None
        self.offset = 0
        self.samples = 0
        self.frames = 0
        self.closed = False

    @torch.inference_mode()
    def accept(self, samples, final=False):
        if self.closed:
            if samples.numel():
                raise RuntimeError("Stream is finished")
            return next(self.model.parameters()).new_empty((0, len(TextCodec.symbols)))
        if samples.ndim != 1 or not torch.isfinite(samples).all():
            raise ValueError("Expected finite mono audio")
        self.samples += samples.numel()
        self.audio = torch.cat((self.audio, samples.to(self.audio)))
        if final and self.samples:
            remaining = (self.samples + 159) // 160 - self.frames
            needed = (remaining - 1) * 160 + 400 if remaining else 0
            self.audio = F.pad(self.audio, (0, max(0, needed - self.audio.numel())))
        features = self.model.frontend.frames(self.audio)
        count = features.shape[0]
        self.frames += count
        self.audio = self.audio[count * 160:]
        self.pending = torch.cat((self.pending, self.model.input_norm(features)))
        c = self.model.config
        if final:
            self.closed = True
            self.pending = F.pad(self.pending, (0, 0, 0, (-self.pending.shape[0]) % c.stack))
        count = self.pending.shape[0] // c.stack
        if not count:
            return self.pending.new_empty((0, len(TextCodec.symbols)))
        stacks = self.pending[:count * c.stack].reshape(1, count, c.stack * c.mels)
        self.pending = self.pending[count * c.stack:]
        logits, self.states = self.model.encode_stacks(stacks, self.states, self.offset)
        self.offset += count
        return logits[0]


def ctc_loss(logits, output_lengths, targets):
    """Fail on unalignable labels, including repeated adjacent characters."""
    for length, target in zip(output_lengths.tolist(), targets):
        required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if not target or required > length:
            raise ValueError(f"CTC target requires {required} frames; available {length}")
    flat = torch.tensor([t for seq in targets for t in seq], dtype=torch.long, device=logits.device)
    sizes = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1), flat,
                      output_lengths.cpu(), sizes, blank=0, reduction="mean", zero_infinity=False)


def save_model(path, model):
    torch.save({"config": asdict(model.config), "model": model.state_dict(),
                "symbols": TextCodec.symbols}, path)


def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["symbols"] != TextCodec.symbols:
        raise ValueError("Checkpoint vocabulary differs")
    model = CompactCTC(Config(**data["config"]))
    model.load_state_dict(data["model"])
    return model.eval()
