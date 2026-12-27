"""Data-independent counterexamples, token order, metrics and treatment checks."""
import torch
from torch.nn import functional as F
from alignment import evidence
from semantic import SemanticResidual, pixels, semantic_loss
from semantic_pilot import (Samples, Pairs, cases, contrast, discrimination, match_by_score,
                            make_reader, train, causal, projected)


def test_input():
    # A 4-pixel line and a 2x2 blob in the same quadrant are indistinguishable
    # to the pooled descriptor. A linear filter can already separate them.
    h = torch.zeros(14, 28)
    h[2, 1:5] = 1
    h[2:4, 15:17] = 1
    ok = torch.ones_like(h, dtype=torch.bool)
    d = evidence(h, ok, 14, 1)[0]
    p = pixels(h, ok, 14, 1)
    assert torch.equal(d[0], d[1])
    filt = p[0, :-1]-p[1, :-1]
    assert torch.equal(p[:, :-1] @ filt, torch.tensor([2., -2.]))
    h = torch.rand(32, 64)
    ok = torch.rand(32, 64) > 0.25
    p = pixels(h, ok, 16, 2)
    for i, pos in enumerate((0, 1, 4, 5, 2, 3, 6, 7)):
        r, c = divmod(pos, 4)
        where = (slice(r*16, r*16+16), slice(c*16, c*16+16))
        assert torch.equal(h[where].masked_fill(~ok[where], 0.5), p[i, :-1].view(16, 16))
    x = torch.randn(8, 16)
    writer = SemanticResidual(torch.randn(16), 16)
    assert torch.equal(x, writer(x, p))
    with torch.no_grad():
        writer.output.weight.normal_()
    assert torch.equal(x, writer(x, p, present=False))
    assert torch.equal(x, writer(x, torch.zeros_like(p)))
    assert ((writer(x, p)-x).norm(dim=-1) <= 0.05001*x.norm(dim=-1)).all()
    assert torch.isfinite(semantic_loss(torch.ones(4), -torch.ones(4)))


class Mini:
    """Test an independent, local linear connector on cached tensor shapes."""
    def __init__(self, pack):
        self.pack = pack
        self.weights = torch.randn(pack*16, 24)

    def project_groups(self, x):
        return x.reshape(len(x), -1, 16*self.pack) @ self.weights

    project = project_groups


def test_split(pack):
    y = torch.zeros(24, 9, pack)
    y[1::2, :2, :] = 1
    x = torch.randn(*y.shape, 16)
    x[..., 0] += y*3
    score = torch.rand_like(y)
    full = torch.rand(*y.shape, 17)
    six = torch.rand(*y.shape, 6)
    full[..., -1] = six[..., -1] = 1
    net = Mini(pack)
    z = F.layer_norm(net.project(x.flatten(1, 2)), (24,))
    d = Samples(x, full, six, y, y.amax((1, 2)), torch.arange(3).repeat_interleave(8),
                torch.tensor([False, False, True, True]*6), z)
    train_a, train_b, held = (d.product != 0) & ~d.half, (d.product != 0) & d.half, d.product == 0
    a, direction = make_reader(d, train_a, True)
    b, _ = make_reader(d, train_b, False)
    # Changing held-out RGB and labels cannot affect the fitted source direction/readout.
    d.x[held] *= 2
    d.z[held] *= 2
    d.gt[held] = d.gt[held].roll(1, 0)
    anew, new_dir = make_reader(d, train_a, True)
    assert torch.equal(anew.weight, a.weight) and torch.equal(new_dir, direction)
    pairs = Pairs(d, train_a)
    idx = pairs.draw(4, torch.Generator().manual_seed(10))
    pos, neg, high, low, slot = idx
    sites, maps, ordered = cases(idx)
    assert not held[sites//9].any() and not held[maps//9].any()
    assert torch.equal(maps[8:12], maps[12:16]) and torch.equal(maps[16:20], maps[20:24])
    assert torch.equal(d.product[pos//9], d.product[neg//9])
    assert torch.equal(ordered[:4], slot)
    for mode in ("rgb", "heat", "add", "six", "joint"):
        w = SemanticResidual(direction, 4, mode)
        train(net, d, w, a, pairs, 11, 3, True, "cpu", batch=4)
        assert w.output.weight.norm() > 0
        result = causal(net, d, w, [a, b], idx, "cpu")
        assert len(result) == 2
        if mode == "rgb":
            assert abs(result[0]["interaction"]) < 1e-5
        assert projected(net, d, w, [a,b], torch.where(held)[0], "cpu").shape == (2, 8, 9, pack)
    p, n = match_by_score(score, y, tol=1.)
    assert (y.flatten()[p] == 1).all() and (y.flatten()[n] == 0).all()
    assert ((p % pack) == (n % pack)).all()
    assert torch.isfinite(contrast(x, y)).all()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_input()
    for count in (1, 4):
        test_split(count)
    y = torch.tensor([0, 1, 1, 0])
    assert discrimination(y.float(), y) == {"auc": 1., "ap": 1.}
    assert discrimination(torch.ones(4), y) == {"auc": 0.5, "ap": 0.5}
    assert discrimination(1-y, y)["auc"] == 0.
    print("Linear counterexample, paired interventions, held-out isolation, AUROC and AP passed.")
