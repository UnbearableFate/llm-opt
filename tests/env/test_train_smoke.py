"""Each optimizer takes 3 real steps on a tiny two-layer MLP: finite loss, parameters change."""

import pytest
import torch
from emerging_optimizers.legacy_soap import SOAP
from emerging_optimizers.orthogonalized_optimizers import Muon
from emerging_optimizers.shampoo import Shampoo
from torch import nn
from torch.optim import AdamW

# Hyper-parameters are smoke-test values, not tuned. Linear layers are bias-free so that every
# parameter is a 2-D matrix (Muon/SOAP/Shampoo take matrix parameters only).
OPTIMIZERS = {
    "AdamW": lambda p: AdamW(p, lr=1e-2),
    "Muon": lambda p: Muon(p, lr=1e-2),
    "SOAP": lambda p: SOAP(p, lr=1e-2),
    "Shampoo": lambda p: Shampoo(p, lr=1e-2),
}


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available: GPU training NOT run"
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPTIMIZERS)
def test_three_steps(name, device):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Tanh(), nn.Linear(32, 4, bias=False))
    model.to(device)
    assert all(p.ndim == 2 for p in model.parameters())
    x = torch.randn(64, 16, device=device)
    y = torch.randn(64, 4, device=device)
    before = [p.detach().clone() for p in model.parameters()]
    opt = OPTIMIZERS[name](model.parameters())

    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    final = nn.functional.mse_loss(model(x), y).item()
    assert torch.isfinite(torch.tensor(losses + [final])).all()
    for b, p in zip(before, model.parameters(), strict=True):
        assert p.device.type == device
        assert torch.isfinite(p).all()
        assert not torch.equal(b, p.detach()), f"{name} left a parameter unchanged"
