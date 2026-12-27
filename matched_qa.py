"""Forward fresh expert correspondences through the native Qwen image grid.

This independent intervention has no learned direction. The frozen detector
chooses reference sites. The RGB tower supplies channel content at those sites.
Only the query side is changed before the merger. No target labels are read.
"""
import json
from pathlib import Path

from safetensors import safe_open
import torch

from budget_control import contrast_step,neighbors
from build_visa import digest
from fresh_metrics import overlap
from match_alignment import normalized
from qwen_eval import evaluate,parser
from task_alignment import TrustGate,amplitude,descriptor,pack_grid,shift_groups
from visa_experts import fingerprint


def resample(features,src,dst):
    """Redistribute channel vectors using exact cell overlap, in raster order."""
    h,w = src
    a,b = dst
    if features.ndim!=2 or len(features)!=h*w or min(h,w,a,b)<1:
        raise ValueError("Invalid feature geometry")
    if (h,w)==(a,b):
        return features
    ch = features.shape[-1]
    wh = overlap(h,a).to(features)
    ww = overlap(w,b).to(features)
    row = (wh @ features.reshape(h,w*ch)).reshape(a,w,ch)
    col = ww @ row.transpose(0,1).reshape(w,a*ch)
    return col.view(b,a,ch).transpose(0,1).reshape(a*b,ch)


def geometry(grid,group,device):
    t,h,w = map(int,grid)
    if t!=1 or h<1 or w<1 or h%group or w%group:
        raise ValueError("Use whole groups on one full-frame still image")
    order = pack_grid(torch.arange(h*w,device=device).reshape(h,w),group)
    return (h,w),order


def retrieve(query,grid,links,reference=None,reference_grid=None,group=2):
    """Broadly applicable to full-frame grids with no discarded pixels."""
    if (reference is None)!=(reference_grid is None) or group not in (1,2):
        raise ValueError("Expected paired normal features and geometry")
    target,q_order = geometry(grid,group,query.device)
    ref = query if reference is None else reference
    origin,r_order = geometry(grid if reference is None else reference_grid,group,query.device)
    if (query.ndim!=2 or ref.ndim!=2 or len(query)!=len(q_order) or len(ref)!=len(r_order)
            or ref.size(-1)!=query.size(-1) or query.device!=ref.device):
        raise ValueError("Expected compatible query and reference tokens")
    if links.ndim!=3 or links.shape[-1]!=3 or links.dtype not in (torch.int16,torch.int32,torch.int64):
        raise ValueError("Expected three raster indices for each detector cell")
    h,w,k = links.shape
    idx = links.long().reshape(-1,k).to(query.device)
    if idx.min()<0 or idx.max()>=h*w or not torch.all(idx.sort(-1).values.diff(dim=-1)>0):
        raise ValueError("Invalid or duplicate matches")
    if reference is None:
        # If either ratio exceeds 2, a large RGB cell can span four detector
        # locations, invalidating exclusion of the same RGB source token.
        if h>2*target[0] or w>2*target[1]:
            raise ValueError("Strict self-match exclusion cannot be guaranteed for this grid")
        here = torch.arange(h*w,device=query.device)[:,None]
        if (torch.maximum((here//w-idx//w).abs(),(here%w-idx%w).abs())<=2).any():
            raise ValueError("Self-neighborhood match in 0-shot evidence")
    feat = normalized(ref)[r_order.argsort()]
    det = resample(feat,origin,(h,w))
    values = det[idx].mean(1)
    return resample(values,(h,w),target)[q_order]


def edits(q,grid,score,links,ref=None,ref_grid=None,budget=.05,methods=("match","wrong")):
    value = retrieve(q,grid,links,ref,ref_grid)
    desc = descriptor(score,grid,16,2).to(q.device)
    w = amplitude(TrustGate.prior(desc),desc)
    z = normalized(q)
    delta = contrast_step(q,z-value,w,budget)
    variants = {}
    for key in methods:
        if key=="match":
            change = delta
        elif key=="opposite":
            change = -delta
        elif key=="wrong":
            change = contrast_step(q,z-shift_groups(value,grid,2),w,budget)
        elif key=="shift":
            change = contrast_step(q,z-value,shift_groups(w,grid,2),budget)
        elif key=="visual":
            change = contrast_step(q,neighbors(q,grid,ref),w,budget)
        else:
            raise ValueError("Unsupported writing direction")
        if not torch.isfinite(change).all():
            raise ValueError("Nonfinite channel update")
        variants[key] = q+change.to(q)
    return variants


class MatchedViews:
    def __init__(self,args):
        self.args = args
        self.product = None
        self.tensor = {}
        meta = json.loads((args.maps/"summary.json").read_text(encoding="utf8"))
        if (meta.get("protocol_index")!=digest(args.index) or meta.get("neighbors")!="top3_raster"
                or meta.get("shots")!=["zero","one"]):
            raise ValueError("Use a complete paired fresh_export matching the selected index")
        if not (0<args.budget<=.1) or len(set(args.methods))!=len(args.methods):
            raise ValueError("Choose a small positive budget and distinct interventions")
        self.meta = meta
        args.maps_sha256 = digest(args.maps/"summary.json")

    def __call__(self,product,rows,i,query,ref,model):
        mode = "zero" if ref is None else "one"
        if product!=self.product:
            self.product = product
            self.tensor.clear()
        if mode not in self.tensor:
            path = self.args.maps/(product+".safetensors")
            with safe_open(str(path),framework="pt") as file:
                info = file.metadata()
                if (info["rows"]!=fingerprint(rows) or info["encoder"]!=self.meta["encoder"]
                        or self.meta["count"]<len(rows)):
                    raise ValueError("Expert, image ID or order mismatch")
                s = file.get_tensor(mode)
                t = file.get_tensor("neighbors_"+mode)
            if s.shape!=(len(rows),self.meta["grid"],self.meta["grid"]) or t.shape!=(*s.shape,3):
                raise ValueError("Incorrect raster shape")
            self.tensor[mode] = (s,t)
        score,links = self.tensor[mode]
        z = edits(query.before,query.grid,score[i],links[i],ref.before if ref else None,ref.grid if ref else None,
                  self.args.budget,self.args.methods)
        for k,x in z.items():
            yield k,model.merge_query(x,ref)


if __name__=="__main__":
    p = parser()
    p.description = __doc__
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--budget",type=float,default=.05)
    p.add_argument("--methods",nargs="+",choices=["match","wrong","shift","opposite","visual"],
                   default=["match","wrong","opposite","visual"])
    args = p.parse_args()
    evaluate(args,MatchedViews(args))
