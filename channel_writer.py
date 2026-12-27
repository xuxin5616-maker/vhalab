"""Learn a signed vector per patch and test explicit, local interventions.

Inputs contain full score patches, original unmerged RGB tokens and optionally
a reference difference. No questions, labels, class IDs, paths or GT masks
are accepted by this module. Slots are consecutive inside the merger group.
"""
import torch
from torch import nn
import torch.nn.functional as F

from task_alignment import compare, descriptor, shift_groups, standardize

DEFAULT_KINDS = ("linear","vision","pooled","joint")
KINDS = DEFAULT_KINDS+("six",)


def six_full(desc,patch):
    """The original six summaries on complete patches, including valid area.

    Use ceil(5%) as in alignment.evidence with Boolean validity. This control
    is only for full-frame inputs. A single valid fraction cannot reconstruct
    the subpixel footprint of padding or crops.
    """
    if patch<4 or patch%2 or desc.ndim!=2 or desc.shape[1]!=patch**2+1:
        raise ValueError("Expected complete, even square patches")
    valid = desc[:,-1:].float()
    if ((valid>1e-6)&(valid<1.-1e-6)).any():
        raise ValueError("Six-number comparison requires fully visible or fully absent patches")
    scores = desc[:,:-1].float()
    quadrants = scores.reshape(-1,2,patch//2,2,patch//2).mean((2,4)).flatten(1)
    peak = scores.topk((patch**2+19)//20,dim=1).values.mean(1,keepdim=True)
    vals = torch.cat((quadrants,peak),dim=1)
    return torch.cat((torch.where(valid>1e-6,vals,0.),valid),dim=1)


def tangent(delta,x):
    """Orthogonal projection onto the complement of shift and radial directions."""
    axis = F.normalize(standardize(x),dim=-1)
    y = delta.float()-delta.float().mean(-1,keepdim=True)
    return y-(axis*y).sum(-1,keepdim=True)*axis


class ChannelWriter(nn.Module):
    def __init__(self,width,kind="joint",patch=16,group=2,rank=32,budget=.05):
        super().__init__()
        if kind not in KINDS or min(width,rank,patch)<1 or group not in (1,2) or not 0<budget<=.1:
            raise ValueError("Unknown writer configuration")
        self.width,self.kind,self.patch,self.group = width,kind,patch,group
        self.budget,self.rank = budget,rank
        cells = patch**2
        if kind=="linear":
            self.up = nn.Linear(cells,width)
            self.local = nn.Linear(cells,1)
        else:
            self.rgb = nn.Linear(width,rank)
            self.diff = nn.Linear(width,rank,bias=False)
            self.slot = nn.Embedding(group**2,rank)
            self.shot = nn.Embedding(2,rank)
            # Keep the same parameter shapes and initialization under ablations.
            self.heat = nn.Linear(cells,rank,bias=False)
            self.mixer = nn.Sequential(nn.Linear(7*rank,2*rank),nn.LayerNorm(2*rank),nn.GELU())
            self.up = nn.Linear(2*rank,width)
            self.local = nn.Linear(2*rank,1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)

    def forward(self,x,desc,diff,shots,*,appearance=None):
        if (x.ndim!=2 or x.shape!=diff.shape or x.shape[1]!=self.width or len(x)%self.group**2
                or desc.shape!=(len(x),self.patch**2+1) or shots not in (0,1)):
            raise ValueError("Expect a registered patch descriptor for every unmerged token")
        if not (torch.all((desc>=0)&(desc<=1)) and torch.isfinite(x).all() and torch.isfinite(diff).all()):
            raise ValueError("Nonfinite tokens or invalid map")
        if not shots and torch.count_nonzero(diff):
            raise ValueError("A zero-reference input cannot include a normal reference difference")
        h = desc[:,:-1].float()-.5
        if self.kind=="six":
            # Same trainable shapes, seed and width as "joint". Repeat only
            # the five score statistics. Coverage is the sixth outside gate.
            small = six_full(desc,self.patch)[:,:5]-.5
            h = small[:,torch.arange(h.shape[1],device=h.device)%5]
        if self.kind=="pooled":
            h = h.mean(-1,keepdim=True).expand_as(h)
        if self.kind=="vision":
            h = torch.zeros_like(h)
        if self.kind=="linear":
            z = h
        else:
            e = self.heat(h).tanh()
            rgb = x if appearance is None else appearance
            if rgb.shape!=x.shape or not torch.isfinite(rgb).all():
                raise ValueError("Invalid appearance control")
            v = self.rgb(standardize(rgb)).tanh()
            u = self.diff(diff.float()).tanh()
            slot = torch.arange(len(x),device=x.device)%(self.group**2)
            seen = torch.full_like(slot,shots)
            z = self.mixer(torch.cat([e,v,u,e*v,e*u,self.slot(slot),self.shot(seen)],dim=1))
        local = self.local(z).squeeze(-1)
        # The direct linear baseline has no learned reliability gate.
        weight = desc[:,-1].float()
        if self.kind!="linear":
            weight = weight*local.sigmoid()
        # Enforce ||delta||_2 <= budget*||x||_2. Start with identical tokens.
        u = self.up(z)
        if self.kind=="linear":
            # Bound only beyond the allowed RMS. Keep small proposals exactly linear.
            u = u/u.square().mean(dim=-1,keepdim=True).clamp_min(1.).sqrt()
        else:
            u = u.tanh()
        direction = tangent(u,x)
        rms = x.float().detach().square().mean(-1,keepdim=True).sqrt()
        delta = direction*rms*self.budget*weight[:,None]
        return delta,local

    def prepare(self,view,score,reference=None):
        if score is None:
            return None
        x = view.before
        h = descriptor(score,view.grid,self.patch,self.group).to(x.device)
        return x,h,compare(x,reference),int(reference is not None)

    def change(self,parts,grid,intervention="aligned"):
        x,h,d,shots = parts
        if intervention=="shift":
            h = shift_groups(h,grid,self.group)
            # Keep coverage and padded locations at their real coordinates.
            h = torch.cat((h[:,:-1],parts[1][:,-1:]),dim=1)
        elif intervention=="neutral":
            h = torch.cat((torch.full_like(h[:,:-1],.5),h[:,-1:]),dim=1)
        elif intervention=="no_diff":
            d = torch.zeros_like(d)
        elif intervention not in {"aligned","opposite","channel_shift","appearance_shift"}:
            raise ValueError("Unknown channel intervention")
        delta,local = self(x,h,d,shots)
        if intervention=="appearance_shift" and self.kind!="linear":
            # Change ONLY the appearance conditioning the writer. Preserve the
            # actual RGB tokens, tangent plane, energy, heat, mask and slot.
            v = shift_groups(x,grid,self.group)
            d_other = shift_groups(d,grid,self.group)
            alt,_ = self(x,h,d_other,shots,appearance=v)
            if ((alt.norm(dim=-1)<1e-10)&(delta.norm(dim=-1)>1e-8)).any():
                raise ValueError("Null appearance control cannot preserve energy")
            delta = F.normalize(alt,dim=-1,eps=1e-10)*delta.norm(dim=-1,keepdim=True)
        if intervention=="opposite":
            delta = -delta
        if intervention=="channel_shift":
            # Moving a direction must not silently move its energy budget.
            relocated = tangent(shift_groups(delta,grid,self.group),x)
            delta = F.normalize(relocated,dim=-1,eps=1e-7)*delta.norm(dim=-1,keepdim=True)
        return delta,local

    def apply_view(self,view,score,reference=None,intervention="aligned"):
        if score is None:
            return view.before
        delta,_ = self.change(self.prepare(view,score,reference),view.grid,intervention)
        return (view.before.float()+delta).to(view.before.dtype)


def region_loss(logits,area):
    """Balanced source-only local supervision. Ignore uncertain border patches."""
    if logits.ndim!=1 or logits.shape!=area.shape or not torch.all((area>=0)&(area<=1)):
        raise ValueError("Expected aligned patch coverage")
    fg,background = area>=.01,area<1e-6
    if not background.any():
        raise ValueError("Missing clean context")
    bg = F.softplus(logits[background]).mean()
    return .5*(bg+F.softplus(-logits[fg]).mean()) if fg.any() else bg
