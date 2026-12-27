"""Small CPU tests for scoped hooks, loss flow, missing maps and cleanup."""
import torch
from torch import nn

from alignment import RankOne, Residual
from integration import auxiliary_losses, fused_pass
from semantic import SemanticResidual


class Merger(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.fc = nn.Linear(64, 12)

    def forward(self, x):
        return self.fc(self.norm(x).reshape(-1, 64))


def test(pack, remaining):
    blocks = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])
    connector = Merger() if pack == 4 else nn.Linear(16, 12)
    for m in (blocks, connector):
        m.eval().requires_grad_(False)
    x = torch.randn((16, 16) if pack == 4 else (2, 9, 16))
    desc = torch.rand(*x.shape[:-1], 6)
    desc[..., 5] = 1.
    alt = desc.roll(1, -2)

    def forward():
        y = x
        for block in blocks:
            y = block(input=y)
        return connector(x=y) if pack == 4 else connector(y)

    raw = forward()
    for w in (RankOne(16), Residual(16, rank=4)):
        with fused_pass(blocks, connector, w, desc, remaining=remaining, pack=pack) as a:
            assert torch.equal(raw, forward())
        with fused_pass(blocks, connector, w, alt, remaining=remaining, pack=pack) as b:
            forward()
        read = nn.Linear(12, pack, bias=False)
        loss = sum(auxiliary_losses(read, a, b, desc, alt))
        loss.backward()
        assert any(p.grad is not None and p.grad.norm() > 0 for p in w.parameters())
        assert all(p.grad is None for m in (connector, blocks) for p in m.parameters())
        with torch.no_grad():
            for p in w.parameters():
                p.add_(torch.randn_like(p)*0.1)
        with fused_pass(blocks, connector, w, desc, remaining=remaining, pack=pack, present=False):
            assert torch.equal(raw, forward())
        assert torch.equal(raw, forward())

    writer = SemanticResidual(torch.randn(16), patch=4)
    h = torch.rand(*x.shape[:-1], 17)
    with torch.no_grad():
        writer.output.weight.normal_()
    with fused_pass(blocks, connector, writer, h, remaining=remaining, pack=pack) as seen:
        assert not torch.equal(raw, forward())
    assert seen.projected.shape == raw.shape and torch.equal(raw, forward())
    for action in ("missing", "twice", "exception"):
        try:
            with fused_pass(blocks, connector, writer, h, remaining=remaining, pack=pack):
                if action == "exception":
                    raise RuntimeError("test cleanup")
                if action == "twice":
                    forward()
                    forward()
        except RuntimeError:
            pass
        else:
            raise AssertionError(action)
        assert torch.equal(raw, forward())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(91)
    for pack in (1, 4):
        for depth in (0, 1, 2):
            test(pack, depth)
    print("Hook identity, gradient, absence, exception cleanup and output shape passed.")
