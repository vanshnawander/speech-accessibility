"""Causality, bounded state, exact streaming and real CTC backward for the 1M model."""
import torch
from scripts.training.indra_ctc import IndraCTC,Config


def test_parameter_target():
    model = IndraCTC()
    assert 950000 <= sum(p.numel() for p in model.parameters()) <= 1150000


def test_streaming_matches_whole_and_bounds_state():
    torch.set_num_threads(1);torch.manual_seed(7)
    model = IndraCTC().eval()
    x = torch.randn(1,514,80)
    with torch.inference_mode():
        full,lengths = model(x,torch.tensor([514]))
        state = model.initial_state(); shapes = [v.shape for v in state]
        outputs = []
        for start in range(0,514,14):
            y,*state = model.step(x[:,start:start+14],*state)
            outputs.append(y)
            assert [v.shape for v in state] == shapes
        torch.testing.assert_close(torch.cat(outputs,1),full,atol=3e-5,rtol=3e-5)
        altered = x.clone();altered[:,200:] = torch.randn_like(altered[:,200:])*9
        other,_ = model(altered,torch.tensor([514]))
        torch.testing.assert_close(full[:,:100],other[:,:100],atol=0,rtol=0)
        assert lengths.tolist() == [257]


def test_odd_length_padding_and_ctc_gradients():
    torch.set_num_threads(1);torch.manual_seed(8)
    model = IndraCTC()
    features = torch.randn(2,151,80)
    logits,lengths = model(features,torch.tensor([151,139]),augment=True)
    loss = torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),
        torch.tensor([1,2,2,3,4,5]),lengths,torch.tensor([3,3]),blank=0)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)>0
    assert lengths.tolist() == [76,70]
