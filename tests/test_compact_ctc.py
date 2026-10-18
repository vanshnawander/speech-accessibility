"""Causal streaming parity and CTC alignment safety, independent of checkpoints."""
import pytest
import torch

from scripts.training.compact_ctc import CompactCTC, Config, TextCodec, ctc_loss


@pytest.fixture(params=[2, 4])
def model(request):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    return CompactCTC(Config(width=32, layers=2, heads=2, left_context=5, kernel=5,
                             dropout=0, stack=request.param)).eval()


@pytest.mark.parametrize("samples", [0, 1, 399, 400, 1600, 16001, 32037])
def test_whole_audio_matches_irregular_stream_chunks(model, samples):
    audio = torch.randn(samples)
    stream = model.stream()
    pieces = [stream.accept(audio[start:start + 733]) for start in range(0, samples, 733)]
    pieces.append(stream.accept(torch.empty(0), final=True))
    actual = torch.cat(pieces)
    if samples:
        with torch.inference_mode():
            features = model.frontend(audio)
            expected, lengths = model(features[None], torch.tensor([len(features)]))
        torch.testing.assert_close(actual, expected[0, :lengths[0]], atol=2e-6, rtol=2e-5)
    else:
        assert actual.shape[0] == 0
    assert stream.accept(torch.empty(0), final=True).numel() == 0
    for k, v, conv in stream.states or []:
        assert k.shape[2] <= model.config.left_context
        assert v.shape[2] <= model.config.left_context
        assert conv.shape[2] == model.config.kernel - 1
    assert stream.audio.numel() < 400


def test_padding_invariance_with_learned_normalization(model):
    with torch.no_grad():
        model.input_norm.bias.fill_(0.2)
    audio = torch.randn(2345)
    features = model.frontend(audio)
    padded = torch.zeros(2, 55, 80)
    padded[0, :len(features)] = features
    padded[1] = torch.randn(55, 80)
    with torch.inference_mode():
        together, lengths = model(padded, torch.tensor([len(features), 55]))
        single, _ = model(features[None], torch.tensor([len(features)]))
    torch.testing.assert_close(together[0, :lengths[0]], single[0], atol=1e-6, rtol=1e-5)
    stream = model.stream()
    actual = torch.cat([stream.accept(audio), stream.accept(torch.empty(0), final=True)])
    torch.testing.assert_close(actual, single[0], atol=1e-6, rtol=1e-5)


def test_ctc_repeated_letters_and_cross_chunk_blank():
    codec = TextCodec()
    l, o = codec.encode("lo")
    assert codec.decode([l, l, 0, l, o, o]) == "llo"
    logits = torch.randn(1, 2, len(codec.symbols), requires_grad=True)
    with pytest.raises(ValueError, match="requires 3 frames"):
        ctc_loss(logits, torch.tensor([2]), [[l, l]])
    loss = ctc_loss(logits, torch.tensor([2]), [[l, o]])
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_no_future_audio_affects_emitted_logits(model):
    prefix = torch.randn(4000)
    first = model.stream().accept(torch.cat((prefix, torch.randn(2000))))
    second = model.stream().accept(torch.cat((prefix, torch.randn(2000))))
    emitted = model.stream().accept(prefix).shape[0]
    torch.testing.assert_close(first[:emitted], second[:emitted])
