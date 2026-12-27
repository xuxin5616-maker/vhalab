"""Learn how much evidence to write along a source-derived defect direction.

At inference only RGB visual tokens and the registered detector map are used.
The direction is fixed from *other*, labeled source images. No GT is an input.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def pixels(heat, valid, patch, group):
    """One aligned view -> ordered original score patches and their covered area.

    The first p*p elements enter Linear(p*p, rank). The last is a validity
    gate only. Missing pixels are neutral after subtracting the constant 0.5.
    """
    if heat.shape != valid.shape or heat.ndim != 2 or heat.device != valid.device:
        raise ValueError("Expected matching 2-D scores and coverage")
    if not heat.is_floating_point() or not ((valid >= 0) & (valid <= 1)).all():
        raise ValueError("Use a calibrated continuous score and valid coverage")
    if patch < 1 or group < 1:
        raise ValueError("Invalid patch or group")
    h, w = (n//patch for n in heat.shape)
    if not h*w or h % group or w % group:
        raise ValueError("Expected complete groups")
    heat = heat.masked_fill(valid == 0, 0.5)
    if not ((heat >= 0) & (heat <= 1)).all():
        raise ValueError("Scores must be finite and in [0,1]")

    def tiles(t):
        x = t.unfold(0, patch, patch).unfold(1, patch, patch)
        return (x.reshape(h//group, group, w//group, group, patch*patch)
                .permute(0, 2, 1, 3, 4).reshape(-1, patch*patch))

    ok = tiles(valid.float())
    data = (tiles(heat.float())-0.5)*ok + 0.5
    return torch.cat((data, ok.mean(-1, keepdim=True)), -1)


def unit_rms(vector):
    scale = vector.float().square().mean().sqrt()
    if not torch.isfinite(scale) or scale < 1e-10:
        raise ValueError("Need a finite, non-degenerate source direction")
    return vector.detach().float()/scale


class SemanticResidual(nn.Module):
    """Per-patch update, applied before the frozen projector/merger.

    mode 'joint' is a visual and heatmap interaction, 'add' removes its product,
    'heat' uses the raw patch alone, 'rgb' omits heat features, and 'six' is
    the earlier statistics control with the same interaction.
    """
    def __init__(self, direction, patch, mode="joint", rank=32, budget=0.05):
        super().__init__()
        if mode not in ("joint", "add", "heat", "rgb", "six"):
            raise ValueError(mode)
        if direction.ndim != 1 or patch < 1 or rank < 1 or not 0 < budget < 1:
            raise ValueError("Invalid direction, patch, rank or update budget")
        self.register_buffer("direction", unit_rms(direction))
        self.mode, self.budget = mode, budget
        self.input_width = 6 if mode == "six" else patch*patch+1
        if mode != "rgb":
            self.heat = nn.Linear(6 if mode == "six" else patch*patch, rank)
        if mode != "heat":
            self.look = nn.Linear(direction.numel(), rank)
        pieces = {"joint": 3, "add": 2, "heat": 1, "rgb": 1, "six": 3}
        self.output = nn.Linear(rank*pieces[mode], 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def coefficient(self, x, desc):
        if (x.shape[:-1] != desc.shape[:-1] or desc.size(-1) != self.input_width
                or x.size(-1) != self.direction.numel()):
            raise ValueError("Expected exactly one descriptor per visual patch")
        desc = desc.to(self.output.weight)
        terms = []
        if self.mode != "rgb":
            patch = desc if self.mode == "six" else desc[..., :-1]
            h = torch.tanh(self.heat(patch-0.5))
            terms.append(h)
        if self.mode != "heat":
            v = torch.tanh(self.look(F.layer_norm(x.to(self.look.weight), (x.size(-1),))))
            terms.append(v)
        if self.mode in ("joint", "six"):
            terms.append(v*h)
        raw = self.output(torch.cat(terms, -1))
        return self.budget*torch.tanh(raw.float())*(desc[..., -1:] > 0)

    def forward(self, x, desc, present=True):
        if not present:
            return x
        amplitude = self.coefficient(x, desc)
        rms = x.float().detach().square().mean(-1, keepdim=True).sqrt()
        return x + (amplitude*rms*self.direction).to(x)


def semantic_loss(m_true, m_false, wrong_true=None, wrong_false=None, *, weight=0.5):
    """Balanced natural BCE plus optional four-way, matched-evidence supervision.

    wrong_true and wrong_false contain logits for real defective and clean
    sites, respectively, each under identical high and low map interventions.
    The same visual truths supervise both interventions.
    """
    if m_true.shape != m_false.shape or not m_true.numel():
        raise ValueError("Use equal numbers of positive and negative patches")
    natural = (F.softplus(-m_true).mean()+F.softplus(m_false).mean())/2
    if wrong_true is None and wrong_false is None:
        return natural
    if wrong_true is None or wrong_false is None or wrong_true.shape != wrong_false.shape:
        raise ValueError("Missing matched counterfactual scores")
    if wrong_true.shape != (2, m_true.numel()):
        raise ValueError("Expected [high/low, pairs] scores")
    conflict = (F.softplus(-wrong_true).mean()+F.softplus(wrong_false).mean())/2
    rank = F.softplus(0.5 - (wrong_true-wrong_false)).mean()
    return natural + weight*(conflict + rank)/2
