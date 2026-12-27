"""A source-trained reliability gate and two separate choices of semantic direction.

Geometry, trust in the expert and the direction written into the vision tower
are independent choices. The language direction is learned from source-only,
order-corrected gradients. The target forward does not need labels or gradients.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from registration import register
from semantic import pixels


def pack_grid(values, group):
    """Row-major HW -> merger order. Downstream special tokens are never included."""
    h,w = values.shape
    if group < 1 or h % group or w % group:
        raise ValueError("Expected a complete grid")
    return values.reshape(h//group,group,w//group,group).permute(0,2,1,3).reshape(-1)


def shift_groups(w, grid, group):
    """Spatial null: move whole groups half a frame, keeping slot and value histogram."""
    t,h,b = map(int,grid)
    if t != 1 or h % group or b % group or len(w)!=h*b:
        raise ValueError("Invalid query geometry")
    return (w.reshape(h//group,b//group,group**2,*w.shape[1:])
            .roll((h//(2*group), b//(2*group)), dims=(0,1)).reshape_as(w))


def descriptor(score, grid, patch=16, group=2):
    t,h,w = map(int,grid)
    if t!=1 or h%group or w%group:
        raise ValueError("Only still images with complete groups")
    # In this experiment both the teacher and RGB cover the entire original.
    # For a crop or letterbox, call register with the real source/view boxes.
    view, valid = register(score, (score.size(1),score.size(0)), (w*patch,h*patch))
    return pixels(view,valid,patch,group)


def standardize(x):
    return F.layer_norm(x.float(), (x.size(-1),))


def compare(query, reference=None, k=4, temperature=.07):
    """Match by appearance rather than assuming coordinates agree across photos.

    Q and K use centered normalized visual features. V is the standardized
    reference feature. Softmax is over the k nearest reference positions.
    """
    x = standardize(query)
    if reference is None:
        return torch.zeros_like(x)
    if (reference.ndim!=2 or query.ndim!=2 or reference.size(-1)!=query.size(-1)
            or k<1 or temperature<=0 or not len(reference)):
        raise ValueError("Invalid same-product support")
    ref = standardize(reference)
    keys = F.normalize(ref,dim=-1)
    out = []
    for q in x.split(256):
        sim, idx = (F.normalize(q,dim=-1) @ keys.T).topk(min(k,len(keys)),dim=-1)
        avg = ((sim/temperature).softmax(-1)[...,None]*ref[idx]).sum(1)
        out.append(q-avg)
    return torch.cat(out)


def unit_rows(x):
    x = x.float()
    rms = x.square().mean(-1,keepdim=True).sqrt()
    if (rms<1e-12).any() or not torch.isfinite(rms).all():
        raise ValueError("Degenerate semantic direction")
    return x/rms


def region_axis(features, coverage, slots, *, cutoff=.01):
    """Within-image positive minus background contrast for each native slot.

    If a tiny defect misses a slot, use this image's pooled contrast in that
    slot, never another image's mask. Return None if no patch qualifies.
    """
    if features.ndim!=2 or len(coverage)!=len(features) or len(features)%slots:
        raise ValueError("Unregistered mask or incomplete group")
    pos = coverage>=cutoff
    neg = coverage<1e-6
    if not pos.any() or not neg.any():
        return None
    shared = features[pos].mean(0)-features[neg].mean(0)
    directions = []
    for j in range(slots):
        x = features[j::slots]
        a,b = pos[j::slots], neg[j::slots]
        directions.append(x[a].mean(0)-x[b].mean(0) if a.any() and b.any() else shared)
    return unit_rows(torch.stack(directions))


def answer_axes(gradients, coverage, slots):
    """Gradients of oriented yes-minus-no margins for both option orders."""
    if gradients.ndim!=3 or gradients.shape[0]!=2:
        raise ValueError("Need two option orders")
    # Equalize whole-image gradient magnitudes before averaging signs.
    per_order = F.normalize(gradients.flatten(1),dim=1).reshape_as(gradients)
    cos = (per_order[0]*per_order[1]).sum()
    combined = per_order.mean(0)
    generic = unit_rows(combined.reshape(-1,slots,combined.shape[-1]).mean(0))
    return region_axis(combined,coverage,slots), generic, float(cos)


class TrustGate(nn.Module):
    """Separate prior log-odds, estimated trust and image-dependent correction."""
    def __init__(self,width,patch,rank=32,heat_branch="dense"):
        super().__init__()
        if heat_branch not in ("dense","pooled","constant"):
            raise ValueError("Unsupported heat ablation")
        self.heat_branch = heat_branch
        self.patch = patch
        self.rgb = nn.Linear(width,rank)
        self.heat = nn.Linear(patch**2,rank)
        self.diff = nn.Linear(width,rank,bias=False)
        self.combine = nn.Linear(5*rank,2)
        nn.init.zeros_(self.combine.weight)
        nn.init.zeros_(self.combine.bias)

    @staticmethod
    def prior(desc):
        if desc.size(-1)<2:
            raise ValueError("Expected raw patch scores plus coverage")
        val = desc[...,:-1].float().mean(-1)
        return torch.logit(val,eps=1e-5).clamp(-4.,4.)

    def forward(self,x,desc,diff):
        if (desc.shape[:-1]!=x.shape[:-1] or x.shape!=diff.shape or desc.shape[-1]!=self.patch**2+1
                or x.size(-1)!=self.rgb.in_features):
            raise ValueError("Gate requires aligned image, evidence and reference difference")
        h = desc[...,:-1].float()-.5
        if self.heat_branch=="pooled":
            h = h.mean(-1,keepdim=True).expand_as(h)
        elif self.heat_branch=="constant":
            h = torch.zeros_like(h)
        e = self.heat(h).tanh()
        v = self.rgb(standardize(x)).tanh()
        u = self.diff(diff.float()).tanh()
        a,b = self.combine(torch.cat([e,v,u,e*v,e*u],-1)).float().unbind(-1)
        trust = 2*torch.sigmoid(a)
        correction = 2*b.tanh()
        return trust*self.prior(desc)+correction, trust, correction


def amplitude(logit,desc):
    """Only positive local evidence is written. No valid area means no update."""
    return (logit*.5).tanh().clamp_min(0)*desc[...,-1].float().clamp(0,1)


def update(x, strength, axis, budget=.05):
    """Delta only. Each direction's RMS is normalized separately per merge slot."""
    if (x.ndim!=2 or strength.shape!=(len(x),) or axis.ndim!=2 or x.size(1)!=axis.size(1)
            or len(x)%len(axis) or not 0 < budget <= 1):
        raise ValueError("Mismatched axis or budget")
    if not torch.all((strength>=0)&(strength<=1)):
        raise ValueError("Amplitude outside normalized bounds")
    rms = x.float().detach().square().mean(-1).sqrt()
    scales = (budget*strength*rms).reshape(-1,len(axis),1)
    return (scales*unit_rows(axis)).reshape_as(x)


def margin_shift(gradient,delta):
    """First-order approximation for training only. Test predictions use the real decoder."""
    if gradient.shape[1:]!=delta.shape:
        raise ValueError("Gradient and residual must use the same patch ordering")
    return torch.einsum("tnd,nd->t",gradient.float(),delta.float())


def write(view, gate, axis, score, reference=None, *, method="joint", shifted=False, budget=.05):
    """Return updated query features. Never modify the reference."""
    if score is None:
        return view.before
    slots = axis.size(0)
    side = math.isqrt(slots)
    if side**2!=slots:
        raise ValueError("Expect a square merger")
    x = view.before
    desc = descriptor(score,view.grid,gate.patch,side).to(x.device)
    if method=="raw":
        m = gate.prior(desc)
    elif method=="joint":
        m = gate(x,desc,compare(x,reference))[0]
    else:
        raise ValueError("Unknown spatial evidence")
    w = amplitude(m,desc)
    if shifted:
        w = shift_groups(w,view.grid,side)
    return x+update(x,w,axis,budget).to(x)
