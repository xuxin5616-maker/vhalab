"""Route a frozen detector's matches through an independent vision tower.

This file only reads anonymized image metadata, raw predictions and RGB states.
All target-dependent scoring is isolated in score_matches.py. The representation
diagnostic never receives target class IDs, the query cohort or defect masks.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from budget_control import centered, contrast_step, reassign
from build_visa import digest
from fresh_index import load_index, local_path, write_json
from fresh_metrics import overlap, spatial
from fresh_scores import SHOTS, map_name
from frozen_towers import Tower
from task_alignment import pack_grid, shift_groups, standardize


BLOCKS = (9,18,27)
SIDE = 24


def parse(path):
    return json.loads(path.read_text(encoding="utf8"))


def to_grid(features,new_side):
    """Cell means of row-major features. The full normalized view is shared."""
    s = math.isqrt(len(features))
    if s*s!=len(features) or features.ndim!=2 or new_side<=0:
        raise ValueError("Expected a square raster")
    if s==new_side:
        return features
    w = overlap(s,new_side).to(features)
    c = features.shape[1]
    # Two small matrix products avoid constructing a dense grid-to-grid matrix.
    y = (w @ features.reshape(s,s*c)).view(new_side,s,c)
    x = w @ y.transpose(0,1).reshape(s,new_side*c)
    return x.view(new_side,new_side,c).transpose(0,1).reshape(-1,c)


def transport(reference,links):
    """Qwen -> expert -> three corresponding values -> Qwen, all in raster."""
    s = math.isqrt(len(reference))
    if links.ndim!=3 or links.shape[0]!=links.shape[1] or links.size(-1)!=3:
        raise ValueError("Expected H by H by 3")
    level = links.size(0)
    if links.dtype not in (torch.int16,torch.int32,torch.int64) or links.min()<0 or links.max()>=level**2:
        raise ValueError("An invalid reference match was supplied")
    native = to_grid(reference,level)
    indices = links.long().reshape(-1,3)
    # The cosine detector averages all three contributions equally.
    value = native.index_select(0,indices[:,0])
    for j in (1,2):
        value.add_(native.index_select(0,indices[:,j]))
    return to_grid(value.div_(3.),s)


def token_order(side=SIDE):
    return pack_grid(torch.arange(side**2).view(side,side),2)


def shift(x,side=SIDE):
    if len(x)!=side**2 or side%4:
        raise ValueError("Wrong shift grid")
    return x.reshape(side,side,*x.shape[1:]).roll((side//2,side//2),dims=(0,1)).reshape_as(x)


def normalized(x):
    return F.normalize(standardize(x),dim=-1)


def distances(q,match):
    if q.shape!=match.shape or q.ndim!=3 or q.shape[0]!=len(BLOCKS):
        raise ValueError("Mismatched query and reference")
    return 1-(q*match).sum(-1).mean(0)


def rank_maps(prior,d,order):
    """Update only where evidence is placed, keeping each 2x2 slot's distribution."""
    if len(prior)!=len(order) or d.shape!=prior.shape or not torch.isfinite(d).all():
        raise ValueError("Unregistered prior or disagreement")
    valid = torch.ones_like(prior,dtype=torch.bool)
    r = centered(d[order],valid)
    delta = .5*(r/(2*r.abs().median().clamp_min(1e-6))).tanh()
    p = prior[order]
    values = {"prior":prior}
    for key,z in [("rank",delta),("rank_shift",shift_groups(delta,[1,SIDE,SIDE],2))]:
        ranked = reassign(p,p+z,valid)
        if not torch.equal(ranked.view(-1,4).sort(0).values,p.view(-1,4).sort(0).values):
            raise AssertionError("An update modified a score or slot")
        values[key] = ranked[order.argsort()]
    return values


def sparse_groups(projector,fixed,query,step,misplaced,order):
    """Unmodified merge groups can reuse their original projection.

    There is no token mixing between complete 2x2 groups in this connector.
    A change to one slot requires recomputing all four slots together.
    """
    width = query.shape[1]
    if (fixed.ndim!=2 or len(fixed)*4!=len(query) or step.shape!=query.shape
            or misplaced.shape!=query.shape or len(order)!=len(query)):
        raise ValueError("Inconsistent frozen or edited merge groups")
    z = fixed[None].expand(4,-1,-1).clone()
    touched = (step.ne(0).any(1)|misplaced.ne(0).any(1))[order].view(-1,4).any(1)
    if touched.any():
        take = order.reshape(-1,4)[touched].reshape(-1)
        q,d,m = query[take],step[take],misplaced[take]
        edits = torch.stack((q+d,q-d,q+m))
        if edits.shape[-1]!=width:
            raise ValueError("Channel width mismatch")
        z[1:,touched] = projector.project_groups(edits)
    return z


def project_edits(projector,q_last,delta,prior,weights,order,fixed=None,verify=None):
    """Read the actual frozen 2x2 connector after equal-budget interventions."""
    strength = (prior.clamp(-4,4)*.5).tanh().clamp_min(0)
    step = contrast_step(q_last,delta,strength,.05)
    # Move the retrieved reference, not the query. Project this control onto
    # the tangent of its own query position, preserving local update magnitude.
    wrong = normalized(q_last)-shift(normalized(q_last)-delta)
    misplaced = contrast_step(q_last,wrong,strength,.05)
    if fixed is None:
        x = torch.stack([q_last,q_last+step,q_last-step,q_last+misplaced])[:,order]
        merged = projector.project(x)
    else:
        merged = sparse_groups(projector,fixed,q_last,step,misplaced,order)
        if verify is not None:
            x = torch.stack([q_last,q_last+step,q_last-step,q_last+misplaced])[:,order]
            dense = projector.project(x)
            rel = (dense-merged).norm()/dense.norm().clamp_min(1e-9)
            gap = (standardize(dense)-standardize(merged)).abs().max()
            if not (rel<2e-5 and gap<5e-4):
                raise ValueError("Dense and local replay disagree")
            verify.append(dict(relative_l2=float(rel),max_abs_normalized=float(gap),
                               active=int((strength>0).sum())))
    weights = weights[order].reshape(-1,4).sum(1)
    y = (weights @ standardize(merged)).contiguous()
    return dict(zip(("merged","away","toward","misplaced"),y.unbind(0)))


def local_cues(q,aligned,wrong,reference=None):
    """Localized features with no truth inputs and no target-dependent scaling."""
    if (q.shape!=aligned.shape or q.shape!=wrong.shape or q.ndim!=3 or
            (reference is not None and reference.shape!=q.shape)):
        raise ValueError("Incompatible layers, raster or channel counts")
    def gap(a):
        return 1-(q*a).sum(-1).mean(0)
    result = dict(aligned=gap(aligned),wrong=gap(wrong),cosine=gap(F.normalize(aligned,dim=-1)),
                  spread=1-aligned.norm(dim=-1).mean(0))
    if reference is not None:
        result["coordinate"] = gap(reference)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid local descriptor")
    return result


def summarize_view(query,ref,raw,links,levels,projector=None,local=None,fixed=None,verify=None,attention=None):
    """Raw Qwen states have shape [3,576,1152] in raster order here."""
    n = SIDE**2
    if (query.ndim!=3 or query.shape[:2]!=(len(BLOCKS),n) or (ref is not None and query.shape!=ref.shape)
            or raw.shape!=links.shape[:2] or levels[1]<=levels[0]):
        raise ValueError("Unexpected feature geometry or calibration")
    order = token_order()
    q = normalized(query)
    r = q if ref is None else normalized(ref)
    source = r.transpose(0,1).flatten(1)
    corresponding = transport(source,links).view(n,len(BLOCKS),-1).transpose(0,1)
    logit = (2*(spatial(raw,SIDE).flatten()-levels[1])/(levels[1]-levels[0]))
    w = (logit.double().clamp(-4,4)/.5).softmax(0).float() - 1/n
    if local is not None:
        wrong = shift(corresponding.transpose(0,1)).transpose(0,1)
        local.update(local_cues(q,corresponding,wrong,None if ref is None else r))
    maps = rank_maps(logit,distances(q,corresponding),order)
    reps = {"position":w}
    for k,u,v,s in zip(BLOCKS,q,corresponding,r):
        name = str(k)+"."
        reps[name+"uniform"] = u.mean(0)
        reps[name+"fixed"] = w@u
        reps[name+"residual"] = w@(u-v)
        reps[name+"wrong"] = w@(u-shift(v))
        if ref is not None:
            reps[name+"coordinate"] = w@(u-s)
    if attention is not None:
        if local is None:
            raise ValueError("Attention requires an output dictionary for diagnostics")
        fields,reads = attention.cues(q,r,links,ref is None,w,BLOCKS[-1],local["aligned"])
        local.update(fields)
        reps.update(reads)
    if projector is not None:
        reps.update(project_edits(projector,query[-1],q[-1]-corresponding[-1],logit,w,order,fixed,verify))
    if any(not v.isfinite().all() for v in list(maps.values())+list(reps.values())):
        raise ValueError("Non-finite output")
    return maps,reps


def states(path,fingerprint):
    with safe_open(str(path),framework="pt") as t:
        m = t.metadata()
        if (m.get("sha256")!=fingerprint or m.get("order")!="Qwen2x2" or m.get("side")!=str(SIDE)
                or set(t.keys())!={"block"+str(k) for k in BLOCKS}):
            raise ValueError("Mismatched or incomplete visual state")
        x = torch.stack([t.get_tensor("block"+str(k)).float() for k in BLOCKS])
    if tuple(x.shape)!=(3,SIDE**2,1152) or not torch.isfinite(x).all():
        raise ValueError("Unexpected layer shape or nonfinite features")
    return x.index_select(1,token_order().argsort())


def connector_hash(net):
    h = sha256()
    for k,t in sorted(net.w.items()):
        h.update(k.encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def validate_inputs(root,features,expert):
    inputs,signature = load_index(root)
    info = parse(features/"complete.json")
    tower = parse(root/"heatmaps"/"qwen35"/"complete.json")
    maps = root/"heatmaps"/expert
    source = parse(maps/"complete.json")
    if any(row["photo_index_sha256"]!=signature for row in (info,tower,source)):
        raise ValueError("Feature or neighbor index mismatch")
    if (info["blocks"]!=list(BLOCKS) or info["order"]!="Qwen2x2" or info["weights"]!=tower["weights"]
            or info["photos"]!=len(tower["dataset_photos"]) or source["encoder"]!=expert
            or info["storage"]!="float16" or source["dataset_photos"]!=tower["dataset_photos"]
            or source["maps"]!=2*len(inputs) or digest(maps/"sha256.json")!=source["sha256_manifest"]):
        raise ValueError("Incomplete experts or mismatched RGB inputs")
    return inputs,signature,source,parse(maps/"sha256.json")


@torch.inference_mode()
def extract(root,features,model,out,expert,threads=4,limit=None,sparse_merge=False,attention=False):
    if out.exists() or root.resolve() in out.resolve().parents or features.resolve() in out.resolve().parents:
        raise ValueError("Use a new experiment directory separate from data")
    if threads<1 or (limit is not None and limit<1):
        raise ValueError("Invalid trial settings")
    torch.set_num_threads(threads)
    rows,signature,info,checks = validate_inputs(root,features,expert)
    project = Tower("qwen35",model,connector_only=True) if model else None
    if sparse_merge and project is None:
        raise ValueError("Sparse projection requires actual merger weights")
    restricted = None
    if attention:
        from correspondence import ReferenceAttention
        restricted = ReferenceAttention(overlap(info["grid"],SIDE),overlap(SIDE,info["grid"]))
    checks_projection = []
    weights = connector_hash(project) if project else None
    out.mkdir(exist_ok=False,parents=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["product"]].append(row)

    def read(path):
        cached = local_path(features,Path(path).stem+".safetensors")
        return states(cached,info["dataset_photos"][path])

    started = perf_counter()
    count = 0
    hashes = {}
    for product,items in sorted(groups.items()):
        values = defaultdict(list)
        ref = read(items[0]["reference"])
        ids = []
        for row in items:
            key = row["id"]
            q = read(row["image"])
            fixed = project.project(q[-1,token_order()][None])[0] if sparse_merge else None
            ids.append(key)
            for mode in SHOTS:
                name = map_name(expert,mode,key)
                path = local_path(root,name)
                if digest(path)!=checks[name]:
                    raise ValueError("A neighbor record changed after generation")
                with np.load(path,allow_pickle=False) as data:
                    raw = torch.from_numpy(data["raw"])
                    match = torch.from_numpy(data["neighbors"])
                local = {}
                maps,reps = summarize_view(q,ref if mode=="one" else None,raw,match,
                                           info["quantiles"][mode],project,local,fixed,
                                           checks_projection if count==0 else None,restricted)
                for group,bank in (("maps",maps),("reps",reps),("local",local)):
                    for k,x in bank.items():
                        values[mode+"."+group+"."+k].append(x)
            count += 1
            if count%100==0:
                print("Encoded",count,"seconds",round(perf_counter()-started,1),flush=True)
            if limit is not None and count>=limit:
                break
        dest = out/(product+".safetensors")
        written = {k:torch.stack(v).contiguous() for k,v in values.items()}
        save_file(written,str(dest),metadata=dict(ids=json.dumps(ids),index=signature))
        hashes[dest.name] = digest(dest)
        print(product,len(ids),"seconds",round(perf_counter()-started,1),flush=True)
        if limit is not None and count>=limit:
            break
    status = dict(queries=count,photo_index_sha256=signature,encoder=expert,source=info["sha256_manifest"],
                  feature_info=digest(features/"complete.json"),connector_fp32_sha256=weights,
                  sparse_merge=sparse_merge,projection_checks=checks_projection,
                  attention_sha256=digest(Path(__file__).with_name("correspondence.py")) if attention else None,
                  outputs=hashes,blocks=list(BLOCKS),code=digest(Path(__file__)),smoke=limit is not None,
                  seconds=perf_counter()-started)
    write_json(out/"complete.json",status)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("root","features","output"):
        cli.add_argument("--"+field,type=Path,required=True)
    cli.add_argument("--model",type=Path,help="Frozen Qwen visual weight folder to include connector diagnostics")
    cli.add_argument("--expert",choices=["dino","rn18","texture"],default="dino")
    cli.add_argument("--threads",type=int,default=4)
    cli.add_argument("--limit",type=int,help="Timing test only, automatic scoring disabled")
    cli.add_argument("--sparse-merge",action="store_true",help="Reuse unchanged groups; check the first query densely")
    cli.add_argument("--attention",action="store_true")
    a = cli.parse_args()
    extract(a.root,a.features,a.model,a.output,a.expert,a.threads,a.limit,a.sparse_merge,a.attention)
