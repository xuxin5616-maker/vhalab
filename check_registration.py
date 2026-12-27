"""Coordinate, padding and area conservation checks. No files or weights."""

import torch
import torch.nn.functional as F

from alignment import evidence
from registration import letterbox_box, register, onevision, qwen


def check_area():
    x = torch.arange(24, dtype=torch.float32).view(4, 6)/24.
    y, weight = register(x, (12, 8), (3, 2))
    assert torch.allclose(y, F.avg_pool2d(x[None], 2)[0])
    assert (weight == 1).all()
    for size in ((13, 9), (1, 1), (5, 10), (7, 16)):
        y, weight = register(x, (12, 8), size)
        assert torch.allclose(y.mean(), x.mean()) and (weight == 1).all()
    # Crop and padding in original-image coordinates.
    y, weight = register(x, (12, 8), (2, 2), view_box=(2, 4, 6, 8))
    assert torch.equal(y, x[2:4, 1:3])
    x = torch.full((2, 2), 0.75)
    y, weight = register(x, (10, 8), (5, 4), source_box=(1, 1, 5, 5))
    assert torch.isclose(weight.sum(), torch.tensor(4.))
    assert weight[0, 0] == 0.25 and weight[1, 1] == 1 and weight[-1, -1] == 0
    assert (y[weight > 0] == 0.75).all() and (y[weight == 0] == 0).all()
    # The observation is a detector letterbox, then a crop on the RGB side.
    box = letterbox_box((12, 4), (12, 12), (0, 4, 12, 8))
    detector = torch.ones(12, 12)
    detector[4:8] = 0
    detector[4:8, 6:] = 0.8
    y, weight = register(detector, (12, 4), (6, 4), source_box=box, view_box=(6, 0, 12, 4))
    assert torch.allclose(y, torch.full_like(y, 0.8)) and (weight == 1).all()
    detector[4:8, 6] = float("nan")
    y, weight = register(detector, (12, 4), (1, 1), source_box=box,
                         view_box=(6, 0, 12, 4), valid=detector.isfinite())
    assert torch.allclose(y, torch.tensor([[0.8]]))
    assert torch.allclose(weight, torch.tensor([[5/6]]))


def check_fractional():
    h = torch.zeros(14, 14)
    h[0, 0] = 1.
    w = torch.zeros_like(h)
    w[:2, :2] = 1
    w[0, 0] = 0.25
    d, _ = evidence(h, w, 14, 1)
    assert torch.allclose(d[0], torch.tensor([0.25/3.25, 0, 0, 0, 0.25, 3.25/196]))
    torch.manual_seed(1)
    h = torch.rand(112, 112)
    mask = torch.rand_like(h) > 0.2
    assert torch.allclose(evidence(h, mask, 14, 1)[0], evidence(h, mask.float(), 14, 1)[0])


def check_views():
    # 768x384 content in a 2x2 768x768 canvas. Top padding is 192 px.
    raw = torch.zeros(384, 768)
    raw[4:18, 412:426] = 1.
    d = onevision(raw, (768, 384), canvas_size=(768, 768))
    assert d.shape == (5, 729, 6)
    assert d[0, :, 4].max() == 1
    # Global, TL, TR, BL, BR. This impulse belongs to TR at r=14, c=2.
    assert d[2, 14*27+2, 4] == 1 and d[2, :, 4].sum() == 1
    assert d[[1, 3, 4], :, 4].sum() == 0
    assert d[2, :13*27, :].sum() == 0
    assert torch.isclose(d[2, 13*27, 5], torch.tensor(4/14))
    dense = onevision(raw,(768,384),canvas_size=(768,768),dense=True)
    assert dense.shape == (5,729,197)
    torch.testing.assert_close(dense[...,196],d[...,5])
    assert dense[2,14*27+2,:196].min()==1
    assert torch.all(dense[2,0,:196]==.5) and dense[2,0,-1]==0
    border = torch.zeros(384,384)
    border[:,378:] = 1
    assert onevision(border,(384,384),dense=True)[...,:196].max()==0
    raw = torch.zeros(32, 64)
    raw[1, 2] = 0.9
    d = qwen(raw, (1024, 512), (1, 32, 64))
    pix = qwen(raw,(1024,512),(1,32,64),dense=True)
    assert pix.shape == (2048,257)
    torch.testing.assert_close(pix[:,:-1].mean(1),d[:,4])
    assert d.shape == (2048, 6)
    assert torch.allclose(d[:, 4].view(-1, 4)[1], torch.tensor([0., 0., 0.9, 0.]))
    # Token position (row=1, col=2) and no false mass from a low-res detector.
    assert torch.isclose(d[:, 4].sum(), torch.tensor(0.9))
    for fn in (lambda: qwen(raw, (64, 32), (2, 2, 4)),
               lambda: register(raw.long(), (64, 32), (64, 32)),
               lambda: onevision(raw, (64, 32), canvas_size=(384, 400))):
        try:
            fn()
        except (ValueError, TypeError):
            continue
        raise AssertionError("Invalid geometry or data type accepted")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_area()
    check_fractional()
    check_views()
    print("Area, fractional coverage, crop, letterbox, AnyRes and Qwen registration passed.")
