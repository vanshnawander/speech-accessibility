"""Runnable CPU example of weight EMA, accumulation, and faithful resume."""
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


def main():
    """Train a toy regressor with parameter EMA, verify faithful resume, and compare validation losses."""
    torch.manual_seed(42)
    model = nn.Linear(3, 1).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    decay = 0.99
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay)).float()
    ema.requires_grad_(False)
    # Make the starting model the first observation; subsequent calls average.
    ema.update_parameters(model)
    x = torch.randn(32, 3)
    y = x.sum(dim=1, keepdim=True)
    for step in range(1, 6):
        optimizer.zero_grad(set_to_none=True)
        for xb, yb in zip(x.chunk(2), y.chunk(2)):
            (nn.functional.mse_loss(model(xb), yb) / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update_parameters(model)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "resume.pt"
        torch.save({"model":model.state_dict(), "optimizer":optimizer.state_dict(),
                    "ema":ema.state_dict(), "decay":decay, "step":step,
                    "rng":torch.get_rng_state()}, path)
        state = torch.load(path, weights_only=True)
        restored = nn.Linear(3, 1).float()
        restored.load_state_dict(state["model"])
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
        restored_optimizer.load_state_dict(state["optimizer"])
        restored_ema = AveragedModel(
            restored, multi_avg_fn=get_ema_multi_avg_fn(state["decay"]),
        ).float()
        restored_ema.load_state_dict(state["ema"])
        restored_ema.requires_grad_(False)
        torch.set_rng_state(state["rng"])
        assert restored_ema.n_averaged.item() == 6
        for before, after in zip(ema.parameters(), restored_ema.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        model.eval()
        ema.eval()
        with torch.inference_mode():
            print({"optimizer_steps":step, "ema_observations":ema.n_averaged.item(),
                   "live_loss":nn.functional.mse_loss(model(x), y).item(),
                   "ema_loss":nn.functional.mse_loss(ema(x), y).item(),
                   "resume_verified":True})


if __name__ == "__main__":
    main()
