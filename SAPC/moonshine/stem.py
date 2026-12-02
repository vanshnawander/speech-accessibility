"""Change how much the Moonshine convolutional stem downsamples the audio.

    python -m moonshine.stem --checkpoint runs/rl_tiny_v2_sum/best --strides 64 3 1 \
        --out runs/students/tiny_stem192_init

Moonshine's encoder starts with three convolutions whose strides are 64, 3 and 2, so one
encoder frame covers 384 samples (24 ms at 16 kHz); Whisper's frames are 20 ms and the
newer Moonshine Streaming models run at about 50 Hz. Dysarthric speech is slow and its
articulation detail is spread thin in time, so a finer frame rate may help. Setting the
last stride to 1 gives 192 samples per frame (12 ms, 83 Hz) and keeps every pretrained
weight: conv1 and conv2 see exactly what they saw before, conv3 is simply evaluated at
every position instead of every second one, and the transformer sees twice as many
frames with rotary positions that count frames, so it has to adapt to the new scale
during fine-tuning. (Changing conv2's stride instead would also change what conv3's
kernel sees, so the pretrained conv3 would match less well.)

The strides are stored in the model config (`stem_strides`), so a checkpoint saved
during training carries them and `student.load_model` restores them on load. Training
sets them through the config key "stem_strides" (part of the locked recipe).

The ONNX exporter in the submission package does not know about this attribute yet; a
package of a model trained this way needs the same stride change in its export.
"""
import argparse
from pathlib import Path

import torch
from torch import nn

from transformers.models.moonshine import modeling_moonshine as hf

from .data import resolve

ORIGINAL_STRIDES = (64, 3, 2)
CONV_NAMES = ('conv1', 'conv2', 'conv3')


def current_strides(model):
    encoder = model.model.encoder
    return tuple(getattr(encoder, name).stride[0] for name in CONV_NAMES)


def set_strides(model, strides):
    """Apply the stem strides to a loaded model and record them in its config (idempotent)."""
    strides = tuple(int(s) for s in strides)
    if len(strides) != 3 or min(strides) < 1:
        raise ValueError(f'stem_strides must be three positive integers, got {strides}')
    encoder = model.model.encoder
    for name, stride in zip(CONV_NAMES, strides):
        getattr(encoder, name).stride = (stride,)
    model.config.stem_strides = list(strides)
    if strides != ORIGINAL_STRIDES:
        # transformers hard-codes 64 * 3 * 2 when it shrinks the attention mask, so the
        # encoder forward is replaced by one that derives the mask from the real strides.
        encoder.forward = stride_aware_forward.__get__(encoder, type(encoder))
    return model


def restore_strides(model):
    """Re-apply the strides a saved checkpoint recorded, if any (called by student.load_model)."""
    saved = getattr(model.config, 'stem_strides', None)
    if saved and tuple(saved) != current_strides(model):
        set_strides(model, saved)
    return model


def frames_per_second(model):
    stride = 1
    for s in current_strides(model):
        stride *= s
    return 16000 / stride


def stride_aware_forward(self, input_values, attention_mask=None, **kwargs):
    """MoonshineEncoder.forward with the attention mask downsampled by the actual strides.

    Mirrors transformers' implementation; only the mask arithmetic differs.
    """
    input_values = input_values.unsqueeze(1)
    hidden_states = torch.tanh(self.conv1(input_values))
    hidden_states = self.groupnorm(hidden_states)
    hidden_states = nn.functional.gelu(self.conv2(hidden_states))
    hidden_states = nn.functional.gelu(self.conv3(hidden_states))
    hidden_states = hidden_states.permute(0, 2, 1)
    frames = hidden_states.shape[1]

    output_attention_mask = None
    if attention_mask is not None:
        total_stride = self.conv1.stride[0] * self.conv2.stride[0] * self.conv3.stride[0]
        attention_mask = attention_mask[..., ::total_stride][..., :frames]
        if attention_mask.shape[-1] != frames:
            raise RuntimeError(f'Mask has {attention_mask.shape[-1]} entries for {frames} frames')
        output_attention_mask = attention_mask

    attention_mask = hf.create_bidirectional_mask(config=self.config, inputs_embeds=hidden_states,
                                                  attention_mask=attention_mask,
                                                  encoder_hidden_states=hidden_states)
    position_ids = torch.arange(0, frames, device=hidden_states.device).unsqueeze(0)
    position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
    for encoder_layer in self.layers:
        hidden_states = encoder_layer(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                      position_embeddings=position_embeddings, **kwargs)
    hidden_states = self.layer_norm(hidden_states)
    return hf.MoonshineEncoderModelOutput(
        last_hidden_state=hidden_states,
        attention_mask=output_attention_mask.int() if output_attention_mask is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True, help='plain Hugging Face Moonshine checkpoint')
    parser.add_argument('--strides', type=int, nargs=3, required=True, metavar=('S1', 'S2', 'S3'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    from .student import load_model
    from .data import load_processor
    model = set_strides(load_model(resolve(args.checkpoint)), args.strides)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    load_processor(resolve(args.checkpoint)).save_pretrained(out)
    print(f'Saved {out}: stem strides {current_strides(model)}, {frames_per_second(model):.1f} frames per second')


if __name__ == '__main__':
    main()
