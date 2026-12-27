"""CPU sanity checks for the design memo. No model weights, data or training.

Run with Python 3.9+ and PyTorch 2.x. Only synthetic tensors are used.
"""

import torch
from torch import nn
import torch.nn.functional as F


from alignment import Residual, alignment_loss, evidence


def check_geometry():
    for p, g, h, w, expected in [(14, 1, 384, 384, 29), (16, 2, 512, 1024, 6)]:
        heat = torch.zeros(h, w)
        heat[p:2*p, 2*p:3*p] = 1
        valid = torch.ones_like(heat, dtype=torch.bool)
        desc, order = evidence(heat, valid, p, g)
        n, m = h//p, w//p
        ref = [(r+dy)*m+c+dx for r in range(0, n, g) for c in range(0, m, g)
               for dy in range(g) for dx in range(g)]
        assert ref == order.tolist()
        assert desc[:, 4].sum() == 1 and desc[expected, 4] == 1
        assert order[expected] == m+2
        if g == 2:
            assert desc[:, 4].view(-1, 4)[1].tolist() == [0, 0, 1, 0]
        if p == 14:
            border = torch.zeros_like(heat)
            border[-6:, :] = 1
            border[:, -6:] = 1
            assert evidence(border, valid, p, g)[0][:, :5].sum() == 0
        print(f"p={p} group={g}  grid={n}x{m}  row=1 col=2 -> index={expected}. All {n*m} indices checked.")
    # Invalid bright padding is ignored, including on a partial patch.
    v = torch.zeros(28, 28, dtype=torch.bool)
    v[:7, :14] = True
    heat = torch.ones(28, 28)
    heat[v] = 0.25
    d, _ = evidence(heat, v, 14, 1)
    assert d[0].tolist() == [0.25, 0.25, 0, 0, 0.25, 0.5] and d[1:].sum() == 0
    # Two non-overlapping peaks with identical whole-patch averages and maxima.
    heat = torch.zeros(14, 28)
    heat[:2, :2] = 1
    heat[12:, 26:] = 1
    d, _ = evidence(heat, torch.ones_like(heat, dtype=torch.bool), 14, 1)
    assert d[0, 4] == d[1, 4] and d[0, :4].sum() == d[1, :4].sum()
    assert d[0, :4].argmax() == 0 and d[1, :4].argmax() == 3
    print("Partial padding, six-pixel border and sub-patch peak checks passed.")


def check_normalization():
    # Unit-scale synthetic data. Affine parameters are omitted for this illustration.
    x = torch.randn(128, 1152, dtype=torch.float64)
    u = torch.randn_like(x)
    norm = lambda z: F.layer_norm(z, (z.size(-1),), eps=1e-6)
    rel = lambda z: float((norm(z)-norm(x)).norm()/norm(x).norm())
    a, b, c = rel(2*x), rel(x+1), rel(x+0.1*u)
    assert a < 1e-5 and b < 1e-12 and c > 0.05
    print(f"Relative LN change for 2x, x+1, x+0.1u: {a:.4g}, {b:.4g}, {c:.4g}.")


def check_swap():
    # Same histogram and same aggregate within one 2x2 group.
    for p, g, h, w in [(14, 1, 384, 384), (16, 2, 512, 1024)]:
        heat1 = torch.full((h, w), 0.2)
        heat2 = heat1.clone()
        heat1[p:2*p, 2*p:3*p] = 0.9
        heat2[:p, 2*p:3*p] = 0.9
        valid = torch.ones_like(heat1, dtype=torch.bool)
        before = evidence(heat1, valid, p, g)[0][:, 4]
        after = evidence(heat2, valid, p, g)[0][:, 4]
        assert torch.equal(before.sort().values, after.sort().values)
        diff = after - before
        assert (diff > 0).nonzero().item() == (2 if g == 1 else 4)
        assert (diff < 0).nonzero().item() == (29 if g == 1 else 6)
        if g == 2:
            u, v = before.reshape(-1, 4), after.reshape(-1, 4)
            assert torch.allclose(u.mean(-1), v.mean(-1))
            assert torch.equal(u.amax(-1), v.amax(-1))
            assert torch.allclose((v-u)[1], torch.tensor([0.7, 0., -0.7, 0.]))
        print(f"Swap at p={p}: +0.7 at {(diff > 0).nonzero().item()}, -0.7 at {(diff < 0).nonzero().item()}.")


def check_gradient(group):
    # Tiny random frozen layers check connectivity, not detection quality.
    d, r, n = 32, 8, 16
    encoder = Residual(d, r)
    tail = nn.TransformerEncoderLayer(d, 4, 64, dropout=0, batch_first=True, norm_first=True)
    bridge = nn.Linear(d*group, 48)
    for layer in (tail, bridge):
        layer.requires_grad_(False).eval()
    read = nn.Linear(48, group, bias=False)
    x = torch.randn(n, d)
    h = torch.rand(n, 6)
    h[:, -1] = 1
    alt = h.roll(1, 0) if group == 1 else h.reshape(-1, 4, 6).roll(1, 1).reshape(-1, 6)

    def features(desc):
        y = tail(encoder(x, desc).unsqueeze(0)).squeeze(0)
        if group == 4:
            y = F.layer_norm(y, (d,), eps=1e-6)
        return bridge(y.reshape(-1, d*group))

    assert torch.equal(encoder(x, h), x)
    before, after = features(alt), features(h)
    diff = after-before
    assert torch.count_nonzero(diff) == 0
    alignment_loss(read, before, after, alt[:, 4], h[:, 4], h[:, 5].bool()).backward()
    g = encoder.up.weight.grad.norm().item()
    assert g > 0 and all(p.grad is None for p in tail.parameters())
    assert all(p.grad is None for p in bridge.parameters())
    assert encoder.look.weight.grad.norm().item() == 0
    with torch.no_grad():
        # Deliberately perturb weights to test bypasses without optimizing anything.
        encoder.up.weight.normal_(0, 0.01)
    assert torch.equal(encoder(x, h, present=False), x)
    assert torch.equal(encoder(x, torch.zeros_like(h)), x)
    assert not torch.equal(features(h), features(alt))
    print(f"Toy group={group}: identity, missing-map bypass and differential loss checked. Initial up gradient norm={g:.4g}.")


if __name__ == "__main__":
    torch.manual_seed(13)
    torch.set_num_threads(1)
    print(f"PyTorch {torch.__version__}. Synthetic CPU checks only.")
    check_geometry()
    check_normalization()
    check_swap()
    check_gradient(1)
    check_gradient(4)
