"""Numerical checks for projected semantic writing. No model downloads."""

import torch
from torch import nn
import torch.nn.functional as F

from projected import ProjectedEvidence, post_fusion


def check(pack):
    k, width, n = 8, 64, 12
    axes = torch.randn(pack, width)
    writer = ProjectedEvidence(axes, 4, k)
    raw = 2.4*torch.randn(n, width)+0.65
    norm = F.layer_norm(raw, (width,))
    normalized = F.layer_norm(raw, (width,), eps=0)
    target = torch.randn(n, pack)*0.003
    change = writer.displacement(normalized, target)
    assert (change.mean(-1).abs() < 1e-6).all()
    assert ((normalized*change).sum(-1).abs() < 1e-6).all()
    # Match a separate direct, dense computation on these tiny dimensions.
    for i in range(n):
        z = normalized[i].double()
        w = writer.axes.double()
        proj = torch.eye(width).double() - torch.ones(width, width).double()/width - z.outer(z)/z.dot(z)
        lam = writer.ridge*(w@w.T).diagonal().mean()
        dense = proj @ w.T @ torch.linalg.solve(w@proj@w.T+lam*torch.eye(pack), target[i].double())
        assert torch.allclose(change[i].double(), dense, atol=1e-7, rtol=1e-4)
    x = torch.randn(n, pack, k)
    h = torch.rand(n, pack, 17)
    h[..., -1] = 1.
    y = writer(raw, x, h)
    assert torch.equal(raw, writer(raw, x, h, present=False))
    assert torch.equal(raw, writer(raw, x, torch.zeros_like(h)))
    assert torch.isfinite(y).all()
    assert ((y-raw).norm(dim=-1) <= 0.0501*(raw-raw.mean(-1, keepdim=True)).norm(dim=-1)).all()
    z1 = F.layer_norm(y, (width,))
    z2 = F.layer_norm(writer(norm, x, h), (width,))
    assert torch.allclose(z1, z2, atol=4e-5, rtol=1e-4)
    # Near-identical or even identical slot directions are handled by damping.
    duplicate = ProjectedEvidence(axes[:1].expand(pack, -1), 4, k)
    assert torch.isfinite(duplicate(raw, x, h)).all()
    gated = ProjectedEvidence(axes, 4, k, mode="gate")
    assert torch.allclose(gated(raw, x, h), y)
    gated(raw, x, h)[:, 0].sum().backward()
    assert gated.gain.weight.grad.norm() > 0

    class Connector(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(pack*k, width)

        def forward(self, x):
            return self.layer(x.reshape(-1, pack*k))
    connector = Connector()
    flat = x.flatten(0, 1)
    original = connector(flat)
    with post_fusion(connector, writer, h.flatten(0, 1)):
        result = connector(x=flat)
    assert torch.equal(original, connector(flat))
    assert torch.allclose(result, writer(original, x, h))


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    check(1)
    check(4)
    print("Damped solve, norm cap, degenerate directions, consistency, hook and gradients passed.")
