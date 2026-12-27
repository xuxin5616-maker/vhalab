"""Controls that hold the amount of expert evidence fixed within a query.

All arguments come from frozen features, score maps and optional training
normals. No class labels, target masks, other queries or questions are used.
"""
import math

import torch
import torch.nn.functional as F

from task_alignment import compare, pack_grid, shift_groups, standardize


def centered(value, valid, slots=4):
    """Median by merger slot, within this image only."""
    if len(value)%slots or value.shape!=valid.shape or value.ndim!=1:
        raise ValueError("Invalid slot input")
    dst = torch.zeros_like(value)
    for k in range(slots):
        keep = valid[k::slots]
        if keep.any():
            part = value[k::slots][keep]
            dst[k::slots][keep] = part - part.median()
    return dst


def reassign(prior, key, valid, slots=4):
    """Move scores, never create or discard any. Preserve exact per-slot values."""
    if (prior.ndim!=1 or len(prior)%slots or prior.shape!=key.shape or prior.shape!=valid.shape
            or not torch.isfinite(key).all() or not torch.isfinite(prior).all()):
        raise ValueError("Invalid rank inputs")
    scores = prior.clone()
    for k in range(slots):
        ids = torch.arange(k,len(key),slots,device=key.device)[valid[k::slots]]
        if len(ids)<2:
            continue
        ordered = ids[key[ids].argsort(stable=True)]
        scores[ordered] = prior[ids].sort().values
    return scores


def neighbors(x,grid,reference=None,group=2,k=4,temperature=.07):
    """Appearance difference in one view, or from a separate normal image."""
    t,h,w = map(int,grid)
    if t!=1 or len(x)!=h*w or h%group or w%group or k<1 or temperature<=0:
        raise ValueError("Invalid support or view")
    if reference is not None:
        return compare(x,reference,k,temperature)
    a = standardize(x)
    keys = F.normalize(a,dim=-1)
    coord = pack_grid(torch.arange(h*w,device=x.device).view(h,w),group)
    rc = torch.stack([coord//w,coord%w],dim=1)
    diff = []
    for q in torch.arange(h*w,device=x.device).split(256):
        near = (rc[q,None]-rc[None,:]).abs().amax(-1)<=2
        if ((~near).sum(1)<k).any():
            raise ValueError("Grid too small for self-exclusion")
        sim = (keys[q]@keys.T).masked_fill(near,-torch.inf)
        value,idx = sim.topk(k,dim=-1)
        avg = ((value/temperature).softmax(-1)[...,None]*a[idx]).sum(1)
        diff.append(a[q]-avg)
    return torch.cat(diff)


def corrected(gate,x,desc,diff,grid,*,distance=None,group=2):
    """Return matched maps. Only 'bounded' and 'joint' may change occupancy."""
    slots = group**2
    prior = gate.prior(desc)
    valid = desc[:,-1]>.99999
    neutral = desc.clone()
    neutral[:,:-1] = .5
    visual = gate(x,neutral,diff)[0]
    joint = gate(x,desc,diff)[0]
    def residual(v):
        return .5*torch.tanh(centered(v,valid,slots))
    adj = residual(visual)
    def ranked(delta):
        return reassign(prior,prior+delta,valid,slots)
    result = {"prior":prior,"joint":joint,"bounded":prior+adj,
              "rank":ranked(adj),"rank_shift":ranked(shift_groups(adj,grid,group)),
              "rank_joint":ranked(residual(joint-prior))}
    if distance is not None:
        # Robust scale for a nonlearned, purely appearance-based control.
        v = distance.float().square().mean(-1).sqrt()
        center = centered(v,valid,slots)
        scale = center[valid].abs().median().clamp_min(1e-6)
        result["rank_knn"] = ranked(.5*(center/(2*scale)).tanh())
    return result


def contrast_step(x, difference, strength, budget=.05):
    """Move away from the matched visual neighbor on the LayerNorm tangent.

    Remove constant offsets and the radial component. In the degenerate case
    there is no meaningful direction, and the update is exactly zero.
    """
    if (x.ndim!=2 or x.shape!=difference.shape or strength.shape!=(len(x),)
            or not 0<budget<=1 or not torch.all((strength>=0)&(strength<=1))):
        raise ValueError("Invalid contrastive update")
    q = standardize(x)
    v = difference.float()
    v = v-v.mean(-1,keepdim=True)
    axis = F.normalize(q,dim=-1)
    tangent = v-(axis*v).sum(-1,keepdim=True)*axis
    norm = tangent.norm(dim=-1,keepdim=True)
    keep = (norm>1e-5*math.sqrt(x.shape[-1])) & (q.norm(dim=-1,keepdim=True)>1e-6)
    direction = torch.where(keep,tangent/norm.clamp_min(1e-9),0.)
    return budget*x.detach().float().norm(dim=-1,keepdim=True)*strength[:,None]*direction
