"""Independent DINO -> SigLIP / LLaVA-OneVision correspondence experiment.

Only image-side features and the frozen projector. Full-frame 384px single
view, 27 by 27 unpadded 14px tokens. The last six pixels stay outside the
visual lattice. The scoring process alone opens any mask, label or cohort ID.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter,time

import numpy as np
from safetensors.torch import save_file
import torch

from budget_control import centered,contrast_step,reassign
from build_visa import digest
from fresh_index import load_index,local_path,write_json
from fresh_scores import map_name,SHOTS
from frozen_towers import Tower,rgb
from match_alignment import normalized,parse,local_cues
from task_alignment import standardize


BLOCKS = (9,18,26)
SIDE = 27
N = SIDE*SIDE
EXTENT = 378
SIZE = 384


def intersections(src,dst=SIDE,src_width=SIZE,dst_width=EXTENT):
    """Unnormalised visible length per target by source interval."""
    if min(src,dst,src_width,dst_width)<=0:
        raise ValueError("Empty field of view")
    x = torch.arange(src+1,dtype=torch.float64)*src_width/src
    y = torch.arange(dst+1,dtype=torch.float64)*dst_width/dst
    return (torch.minimum(y[1:,None],x[None,1:])-torch.maximum(y[:-1,None],x[None,:-1])).clamp_min(0)


def weights(length):
    area = length.sum(1,keepdim=True)
    if not torch.all(area>0):
        raise ValueError("A cell outside the visual field cannot be extrapolated")
    return (length/area).float()


def redistribute(x,mat):
    to,src = mat.shape
    if x.ndim!=2 or x.size(0)!=src**2:
        raise ValueError("Expected square grids with raster-order features")
    width = x.shape[1]
    a = (mat @ x.reshape(src,-1)).view(to,src,width)
    b = mat @ a.transpose(0,1).reshape(src,-1)
    return b.view(to,to,width).transpose(0,1).reshape(to*to,width)


def shift(x):
    if x.size(0)!=N:
        raise ValueError("Unexpected OneVision raster")
    return x.reshape(SIDE,SIDE,-1).roll((SIDE//2,)*2,(0,1)).reshape_as(x)


def neighbors(source,links,forward,reverse,single):
    side = forward.shape[1]
    if (source.ndim!=3 or source.shape[:2]!=(len(BLOCKS),N) or links.shape!=(side,side,3)
            or links.dtype not in (torch.int16,torch.int32,torch.int64)):
        raise ValueError("Expected three layers, three raster matches per detector patch")
    idx = links.long().reshape(-1,3)
    if idx.min()<0 or idx.max()>=side**2 or (idx.sort(1).values.diff(dim=1)==0).any():
        raise ValueError("Malformed correspondences")
    pos = torch.arange(side**2)[:,None]
    if single:
        if (forward>0).sum(dim=1).max()>3 or (torch.maximum(
                (pos//side-idx//side).abs(),(pos%side-idx%side).abs())<=2).any():
            raise ValueError("Cannot guarantee 0-shot self-neighborhood exclusion")
    parts = source.transpose(0,1).flatten(1)
    a = redistribute(parts,reverse)
    v = a.index_select(0,idx[:,0])
    for j in (1,2):
        v.add_(a.index_select(0,idx[:,j]))
    b = redistribute(v.div_(3.),forward)
    return b.view(N,len(BLOCKS),-1).transpose(0,1)


def connector(net,original,fixed,q,matched,prior,w):
    """Project changed tokens only. Projector is position-wise, without attention."""
    strength = (.5*prior.clamp(-4,4)).tanh().clamp_min(0)
    nz = strength>0
    base = w@fixed
    out = {"merged":base}
    if not nz.any():
        return dict(merged=base,away=base,toward=base,misplaced=base)
    a = original[nz]
    step = contrast_step(a,(q-matched)[nz],strength[nz],.05)
    wrong = contrast_step(a,(q-shift(matched))[nz],strength[nz],.05)
    proposed = torch.stack((a+step,a-step,a+wrong))
    z = standardize(net.project_groups(proposed))
    for name,values in zip(("away","toward","misplaced"),z):
        # Reassemble and use exactly the same weights, including all unchanged tokens.
        full = fixed.clone()
        full[nz] = values
        out[name] = w@full
    return out


def summarize(q,normal,original,fixed,raw,links,levels,net,forward,reverse,attention=None):
    r = normal if normal is not None else q
    v = neighbors(r,links,forward,reverse,normal is None)
    if raw.shape!=links.shape[:2] or levels[1]<=levels[0] or not torch.isfinite(raw).all():
        raise ValueError("Detector scale or grid mismatch")
    prior = 2*((forward@raw@forward.T).flatten()-levels[1])/(levels[1]-levels[0])
    w = (prior.double().clamp(-4,4)/.5).softmax(0).float()-1/N
    values = {"maps.prior":prior,"reps.position":w}
    wrong = shift(v.transpose(0,1)).transpose(0,1)
    for key,signal in local_cues(q,v,wrong,normal).items():
        values["local."+key] = signal
    d = 1-(q*v).sum(-1).mean(0)
    valid = torch.ones_like(d,dtype=torch.bool)
    center = centered(d,valid,1)
    correction = .5*(center/(2*center.abs().median().clamp_min(1e-6))).tanh()
    for name,u in [("rank",correction),("rank_shift",shift(correction))]:
        values["maps."+name] = reassign(prior,prior+u,valid,1)
    for k,x,y,z in zip(BLOCKS,q,v,r):
        key = f"reps.{k}."
        values[key+"uniform"] = x.mean(0)
        values[key+"fixed"] = w@x
        values[key+"residual"] = w@(x-y)
        values[key+"wrong"] = w@(x-shift(y))
        if normal is not None:
            values[key+"coordinate"] = w@(x-z)
    if attention is not None:
        fields,features = attention.cues(q,r,links,normal is None,w,BLOCKS[-1],values["local.aligned"])
        values.update({"local."+k:t for k,t in fields.items()})
        values.update({"reps."+k:t for k,t in features.items()})
    for key,t in connector(net,original,fixed,q[-1],v[-1],prior,w).items():
        values["reps."+key] = t
    if any(not t.isfinite().all() for t in values.values()):
        raise ValueError("Nonfinite representation")
    return values


@torch.inference_mode()
def run(root,model,out,threads,limit=None,until=None,attention=False):
    if threads<1 or (limit is not None and limit<1) or out.exists() or root.resolve() in out.resolve().parents:
        raise ValueError("Use a new output directory outside the audited dataset")
    if until is not None and (until.tzinfo is None or time()>=until.timestamp()):
        raise ValueError("Choose a future timezone-aware stop time")
    torch.set_num_threads(threads)
    rows,index = load_index(root)
    folder = root/"heatmaps"/"dino"
    meta = parse(folder/"complete.json")
    audit = parse(root/"checks.json")
    if (digest(folder/"complete.json")!=audit["experts"]["dino"]["complete_sha256"] or
            meta["photo_index_sha256"]!=index or meta["grid"]!=32 or meta["maps"]!=2*len(rows)
            or digest(folder/"sha256.json")!=meta["sha256_manifest"] or meta["encoder"]!="dino"):
        raise ValueError("Expected complete DINO regeneration")
    hashes = parse(folder/"sha256.json")
    net = Tower("onevision",model)
    if net.depth!=26 or net.count!=N or net.group!=1:
        raise ValueError("Use the fixed full-view OneVision weights")
    started = perf_counter()
    lengths = intersections(meta["grid"])
    forward,reverse = weights(lengths),weights(lengths.T)
    restricted = None
    if attention:
        from correspondence import ReferenceAttention
        restricted = ReferenceAttention(forward,reverse)
    groups = defaultdict(list)
    for row in rows:
        groups[row["product"]].append(row)
    status = dict(encoder="dino",blocks=list(BLOCKS),photo_index_sha256=index,smoke=limit is not None,
                  code=digest(Path(__file__)),source=meta["sha256_manifest"],view=SIZE,visible=EXTENT,
                  attention_sha256=digest(Path(__file__).with_name("correspondence.py")) if attention else None,
                  tower="onevision",weights={p.name:digest(p) for p in sorted(model.glob("model*.safetensors"))},
                  outputs={})
    if not status["weights"]:
        raise ValueError("Missing model files")
    out.mkdir(exist_ok=False,parents=True)
    def read(name):
        if until is not None and time()>=until.timestamp():
            raise TimeoutError("User requested stop time reached")
        image = local_path(root,name)
        if digest(image)!=meta["dataset_photos"][name]:
            raise ValueError("The RGB does not correspond to this score grid")
        bank = net.prefix(rgb(image),[net.depth-k for k in BLOCKS])
        # Use the same rounding as the compact Qwen feature cache, then FP32 arithmetic.
        return torch.stack([bank[net.depth-k][0].half().float() for k in BLOCKS])
    count = 0
    for product,group in sorted(groups.items()):
        data = defaultdict(list)
        ids = []
        normal = normalized(read(group[0]["reference"]))
        for row in group:
            example = read(row["image"])
            q = normalized(example)
            fixed = standardize(net.project(example[-1][None])[0])
            key = row["id"]
            ids.append(key)
            for mode in SHOTS:
                path = map_name("dino",mode,key)
                p = local_path(root,path)
                if digest(p)!=hashes[path]:
                    raise ValueError("Changed DINO map")
                with np.load(p,allow_pickle=False) as f:
                    raw,links = torch.from_numpy(f["raw"]),torch.from_numpy(f["neighbors"])
                values = summarize(q,normal if mode=="one" else None,example[-1],fixed,raw,links,
                                   meta["quantiles"][mode],net,forward,reverse,restricted)
                for k,v in values.items():
                    data[mode+"."+k].append(v)
            count += 1
            if count%50==0:
                print("Encoded",count,"seconds",round(perf_counter()-started,2),flush=True)
            if limit and count>=limit:
                break
        dest = out/(product+".safetensors")
        save_file({k:torch.stack(v).contiguous() for k,v in data.items()},str(dest),
                  metadata={"ids":json.dumps(ids),"index":index})
        status["outputs"][dest.name] = digest(dest)
        print(product,len(ids),round(perf_counter()-started,2),flush=True)
        if limit and count>=limit:
            break
    status.update(queries=count,seconds=perf_counter()-started)
    write_json(out/"complete.json",status)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("root","model","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--limit",type=int)
    p.add_argument("--until",type=datetime.fromisoformat)
    p.add_argument("--attention",action="store_true")
    a = p.parse_args()
    run(a.root,a.model,a.output,a.threads,a.limit,a.until,a.attention)
