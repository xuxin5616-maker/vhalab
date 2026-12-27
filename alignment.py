"""Local, spatially registered evidence and a zero-start visual residual."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def evidence(heat, valid, patch, group):
    """One processed view, already registered. Both inputs are [H,W].

    Return descriptors [tokens,6] and the raster patch index of each token.
    Scores use a fixed nonnegative scale in [0,1]. Validity can be a Boolean
    mask or a float giving the covered fraction of each pixel.
    """
    if heat.ndim != 2 or heat.shape != valid.shape or heat.device != valid.device:
        raise ValueError("Expected matched [H,W] scores and validity on one device")
    if valid.dtype != torch.bool and not valid.is_floating_point():
        raise ValueError("Validity must be Boolean or fractional coverage")
    if not ((valid >= 0) & (valid <= 1)).all():
        raise ValueError("Coverage must be finite and in [0,1]")
    if patch <= 0 or patch % 2 or group < 1 or min(heat.shape) < patch:
        raise ValueError("Need an even patch size and at least one complete patch")
    heat = heat.float()
    inside = valid > 0
    if not (torch.isfinite(heat[inside]) & (heat[inside] >= 0) & (heat[inside] <= 1)).all():
        raise ValueError("Valid scores must be finite and in [0,1]")
    h, w = (n // patch for n in heat.shape)
    if h % group or w % group:
        raise ValueError("Incomplete merge groups. Check the actual view transform")
    # Reproduce [group_row, group_col, row_in_group, col_in_group].
    order = (torch.arange(h*w, device=heat.device).view(h//group, group, w//group, group)
             .permute(0, 2, 1, 3).reshape(-1))

    def tiles(t):
        return t.unfold(0, patch, patch).unfold(1, patch, patch).reshape(-1, patch, patch)[order]

    def quadrants(t):
        return t.reshape(-1, 2, patch//2, 2, patch//2).sum((2, 4)).flatten(1)

    weight = tiles(valid).float()
    values = tiles(heat).masked_fill(weight == 0, 0)
    means = quadrants(values*weight) / quadrants(weight).clamp_min(1e-12)
    count = weight.sum((1, 2))
    if valid.dtype == torch.bool:
        k = (count/20).ceil().clamp_min(1)
        top = values.flatten(1).topk(math.ceil(patch*patch/20), dim=1).values
        keep = torch.arange(top.size(1), device=heat.device)[None, :] < k[:, None]
        peak = (top * keep).sum(1)/k
    else:
        # Count partial pixels by their valid area, including the last one in the tail.
        target = torch.minimum((count/20).ceil(), count)
        top, indices = values.flatten(1).sort(dim=1, descending=True)
        mass = weight.flatten(1).gather(1, indices)
        take = torch.minimum((target[:, None] - (mass.cumsum(1)-mass)).clamp_min(0), mass)
        peak = ((top*take).sum(1)/target.clamp_min(1e-12)).clamp(0, 1)
    return torch.cat((means, peak[:, None], (count/(patch*patch))[:, None]), 1), order


class Residual(nn.Module):
    """Example only. Logic is shared, parameters are specific to the backbone."""
    def __init__(self, width, rank=32):
        super().__init__()
        self.look = nn.Linear(width, rank, bias=False)
        self.map = nn.Linear(6, rank, bias=False)
        self.up = nn.Linear(2*rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, desc, present=True):
        if not present:
            return x
        if x.shape[:-1] != desc.shape[:-1] or desc.shape[-1] != 6:
            raise ValueError("Scores and tokens must correspond exactly, without broadcasting")
        # The 6th coordinate is valid area. A valid zero map may differ from a missing map.
        work = x.to(dtype=self.look.weight.dtype)
        a = self.map(desc.to(work))
        v = torch.tanh(self.look(F.layer_norm(work, (x.shape[-1],))))
        scale = work.detach().std(-1, unbiased=False, keepdim=True).clamp_min(1e-6)
        return x + (scale * self.up(torch.cat([a, a*v], -1))).to(x)


def cap_update(x, proposal, ratio=0.05):
    """Optional per-token norm budget. The zero update still receives gradients."""
    if x.shape != proposal.shape or ratio <= 0:
        raise ValueError("Expected equally shaped features and a positive norm budget")
    delta = proposal.float() - x.float()
    bound = x.detach().float().norm(dim=-1, keepdim=True) * ratio
    scale = (bound / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
    return x + (scale*delta).to(x)


class RankOne(nn.Module):
    """A learned channel direction for centered local scores. One parameter per channel."""
    def __init__(self, width, center=0.5, budget=0.05):
        super().__init__()
        if width < 1 or not 0 <= center <= 1 or not 0 < budget < 1:
            raise ValueError("Invalid width, center or norm budget")
        self.u = nn.Parameter(torch.zeros(width))
        self.center, self.budget = center, budget

    def forward(self, x, desc, present=True):
        if not present:
            return x
        if x.shape[:-1] != desc.shape[:-1] or desc.shape[-1] != 6 or x.size(-1) != self.u.numel():
            raise ValueError("Pass a descriptor for each patch and the correct feature width")
        work = x.float()
        desc = desc.to(work)
        s = (desc[..., 4:5] - self.center) * (desc[..., 5:6] > 0)
        rms = work.detach().square().mean(-1, keepdim=True).sqrt()
        proposal = work + s*rms*self.u.float()
        return cap_update(work, proposal, self.budget).to(x)


def value_loss(read, features, scores, valid, center=0.5):
    """One-pass recovery. 'features' may be standardized using fixed training statistics."""
    if features.ndim != 2 or read.bias is not None:
        raise ValueError("Expected one view and one shared bias-free linear readout")
    n = features.size(0) * read.out_features
    if scores.shape != (n,) or valid.shape != (n,):
        raise ValueError("Expected pre-merge scores and their validity")
    pred = read(features.to(read.weight)).float().flatten() + center
    keep = valid.to(device=pred.device, dtype=torch.bool)
    if not keep.any():
        return pred.sum()*0.
    return F.smooth_l1_loss(pred[keep], scores.detach().to(pred)[keep])


def alignment_loss(read, before, after, score_before, score_after, valid):
    """Recover a signed score change from a frozen connector's output change.

    All inputs refer to a single matched view, without special tokens.
    The mapping assumes consecutive fixed groups. Do not use for query resamplers.
    """
    if before.shape != after.shape or before.ndim != 2 or read.bias is not None:
        raise ValueError("Use [tokens,width] features and one bias-free shared readout")
    n = before.shape[0] * read.out_features
    if any(t.shape != (n,) for t in (valid, score_before, score_after)):
        raise ValueError("One score per pre-merge patch required")
    pred = read((after.float() - before.float()).to(read.weight))
    ref = (score_after.float() - score_before.float()).detach().reshape_as(pred).to(pred)
    valid = valid.reshape_as(pred).to(device=pred.device, dtype=torch.bool)
    if not valid.any():
        return pred.sum()*0.
    # Avoid flooding sparse changes with unchanged background.
    err = F.smooth_l1_loss(pred.float(), ref.float(), reduction="none")
    changed = valid & (ref.abs() > 1e-6)
    static = valid & ~changed
    terms = [err[sel].mean() for sel in (changed, static) if sel.any()]
    return torch.stack(terms).mean()
