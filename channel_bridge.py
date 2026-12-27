"""Scoped injection for an existing Qwen or OneVision forward in eager PyTorch.

Use one episode per call. Query first, then at most one independent normal.
Pass the actual RGB processor's grids or tile canvases, never a guessed size.
This bridge owns no weights. The optional normal and all text stay untouched.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from integration import fused_pass
from registration import onevision,qwen
from task_alignment import compare


@dataclass(frozen=True)
class Layout:
    """Sizes are (width,height). A missing canvas denotes a single square view."""
    size: tuple
    canvas: tuple = None


class QueryOnly:
    """Wrap a trained ChannelWriter as a once-per-forward visual hook."""
    def __init__(self,head,grids,intervention,views=False):
        self.head,self.grids,self.name,self.views = head,grids,intervention,views
        self.input_width = head.patch**2+1
        self.local = []

    def patch(self,x,evidence,grid,ref=None):
        d = compare(x,ref)
        parts = x,evidence.to(x.device,dtype=torch.float32),d,int(ref is not None)
        step,local = self.head.change(parts,grid,self.name)
        if not torch.isfinite(step).all() or (step.norm(dim=-1)>self.head.budget*x.float().norm(dim=-1)+1e-5).any():
            raise ValueError("Invalid adapter step")
        self.local.append(local)
        return (x.float()+step).to(x)

    def __call__(self,x,desc,*,present):
        if x.shape[-1]!=self.head.width or not x.is_floating_point():
            raise ValueError("Unexpected vision tower width or dtype")
        if not present:
            return x
        if any(t.device!=x.device or t.dtype!=torch.float32 for t in self.head.parameters()):
            raise ValueError("Place the small adapter on the visual input device in FP32")
        with torch.autocast(device_type=x.device.type,enabled=False):
            if not self.views:
                _,h,w = self.grids[0]
                ref = x[h*w:] if len(self.grids)==2 else None
                if x.ndim!=2:
                    raise ValueError("Expected a single packed query and optional reference")
                out = self.patch(x[:h*w],desc[:h*w],self.grids[0],ref)
                return torch.cat([out,ref],0) if ref is not None else out
            nq = len(self.grids)
            if x.ndim!=3 or x.size(1)!=729 or len(x)<nq:
                raise ValueError("Expected consecutive whole OneVision views")
            normals = x[nq:]
            mask = (desc[nq:,:,-1]>.99999).to(device=x.device)
            views = []
            for j,grid in enumerate(self.grids):
                ref = None
                if len(normals):
                    # Base compares with base. Local views use fully observed
                    # normal tiles; absent tiles fall back to the normal base.
                    if j>0 and len(normals)>1 and mask[1:].any():
                        ref = normals[1:][mask[1:]]
                    else:
                        ref = normals[0][mask[0]]
                    if not len(ref):
                        raise ValueError("No valid normal patches")
                views.append(self.patch(x[j],desc[j],grid,ref))
            return torch.cat([torch.stack(views),normals],0)


@contextmanager
def qwen_pass(merger,writer,score,original_size,image_grid_thw,*,valid=None,source_box=None,
              intervention="aligned"):
    """Full image pass, no extra tokens. Both shots must share one merger call."""
    grids = [tuple(map(int,g)) for g in image_grid_thw]
    if (writer.patch,writer.group)!=(16,2) or len(grids) not in (1,2):
        raise ValueError("Expected Qwen 16-pixel patches, 2x2 merge, one query plus optional reference")
    for t,h,w in grids:
        if t!=1 or min(h,w)<=0 or h%2 or w%2:
            raise ValueError("Invalid Qwen still image geometry")
    if score is None:
        valid,source_box = None,None
    dummy = torch.ones(1,1)
    evidence = qwen(score if score is not None else dummy,original_size,grids[0],
                    valid=valid,source_box=source_box,dense=True)
    if len(grids)==2:
        _,h,w = grids[1]
        evidence = torch.cat([evidence,evidence.new_zeros((h*w,257))])
    branch = QueryOnly(writer,grids,intervention)
    with fused_pass([],merger,branch,evidence,pack=4,present=score is not None) as capture:
        yield capture


@contextmanager
def onevision_pass(projector,writer,score,layout,reference=None,*,valid=None,source_box=None,
                   intervention="aligned"):
    """Full-frame base first, then the exact unpadded-or-padded canvas tile order.

    Lists of ROI or video crops are not accepted by this layout. Use the
    single matching view, or reproduce the RGB crop geometry explicitly.
    """
    if (writer.patch,writer.group)!=(14,1):
        raise ValueError("OneVision needs its own unmerged 14-pixel adapter")
    if score is None:
        valid,source_box = None,None
    dummy = torch.ones(1,1)
    evidence = onevision(score if score is not None else dummy,layout.size,canvas_size=layout.canvas,
                         valid=valid,source_box=source_box,dense=True)
    grids = [(1,27,27)]*len(evidence)
    if reference is not None:
        other = onevision(dummy,reference.size,canvas_size=reference.canvas,dense=True)
        evidence = torch.cat([evidence,other.to(evidence)])
    branch = QueryOnly(writer,grids,intervention,views=True)
    with fused_pass([],projector,branch,evidence,pack=1,present=score is not None) as capture:
        yield capture
