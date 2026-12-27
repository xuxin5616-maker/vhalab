"""Discriminate true defect cells from hot false positives at a fixed site.

Evaluation only. Pair each positive with two negatives whose teacher scores
strictly bracket its score. No choice of method is available at matching time.
Products are the units of uncertainty, not the reused negatives or pixels.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from analysis_stats import boot
from build_visa import digest
from fresh_index import load_index,local_path,write_json
from fresh_scores import SHOTS
from match_alignment import parse
from package_pilot import records
from score_matches import read_tensors
from score_onevision import coverage


CALIPER = .25


def brackets(logits,area):
    """Inputs [abnormal images, raster positions] in a single product."""
    if (logits.shape!=area.shape or logits.ndim!=2 or len(logits)==0 or
            not torch.isfinite(logits).all() or not torch.isfinite(area).all()
            or area.min()<0 or area.max()>1.0001):
        raise ValueError("Expected bounded coverage and finite scores")
    hot = logits.double()>0
    eligible = hot & (area>=.01)
    false_alarm = hot & (area<=1e-6)
    keep = []
    for cell in eligible.any(0).nonzero().flatten().tolist():
        pos = eligible[:,cell].nonzero().flatten()
        neg = false_alarm[:,cell].nonzero().flatten()
        if len(neg)<2:
            continue
        gaps = logits[neg,cell].double()[None,:]-logits[pos,cell].double()[:,None]
        below = torch.where(gaps<0,-gaps,torch.inf)
        above = torch.where(gaps>0,gaps,torch.inf)
        d0,i0 = below.min(1)
        d1,i1 = above.min(1)
        ok = (d0<=CALIPER)&(d1<=CALIPER)
        if ok.any():
            keep.append(torch.stack((pos[ok],neg[i0[ok]],neg[i1[ok]],torch.full_like(pos[ok],cell)),1))
    selected = torch.cat(keep,0) if keep else torch.empty(0,4,dtype=torch.long)
    counts = dict(abnormal=len(area),positive_cells=int((area>=.01).sum()),
                  hot_true=int(eligible.sum()),hot_false=int(false_alarm.sum()),
                  hot_images=int(eligible.any(1).sum()),triplets=len(selected),
                  images=int(selected[:,0].unique().numel()),negative_images=int(selected[:,1:3].unique().numel()),
                  sites=int(selected[:,3].unique().numel()))
    return selected,counts


def win(value,rows):
    """Two votes per cell, then equal queries. Ties are half-correct."""
    a,b,c,j = rows.T
    if not len(a) or value.ndim!=2 or not torch.isfinite(value).all():
        raise ValueError("Need finite observations and at least one complete triplet")
    dif = value[a,j,None]-torch.stack((value[b,j],value[c,j]),1)
    credit = ((dif>0).double()+.5*(dif==0)).mean(1)
    total = torch.zeros(len(value),dtype=torch.float64).scatter_add_(0,a,credit)
    size = torch.bincount(a,minlength=len(value))
    return (total[size>0]/size[size>0]).mean().item()


def measure(bank,chosen,truth,mode):
    fields = ["aligned","wrong","cosine","spread"]+(["coordinate"] if mode=="one" else [])
    if mode+".local.attend" in bank:
        fields += ["attend","decoy"]
    vals = {k:bank[mode+".local."+k][chosen] for k in fields}
    prior = bank[mode+".maps.prior"][chosen]
    if any(v.shape!=prior.shape for v in vals.values()):
        raise ValueError("Unregistered cues")
    triplets,counts = brackets(prior,truth)
    if not len(triplets):
        return dict(counts=counts)
    a,b,c,j = triplets.T
    if ((a==b)|(a==c)|(b==c)).any():
        raise AssertionError("A triplet repeated a photo")
    scores = {k:win(v,triplets) for k,v in {"teacher":prior,**vals}.items()}
    if scores["teacher"]!=.5:
        raise AssertionError("Matching failed to exactly balance teacher ranks")
    return dict(counts=counts,scores=scores,
                mean_gaps=[(prior[a,j]-prior[k,j]).abs().mean().item() for k in (b,c)])


def aggregate(by_product):
    total = {k:sum(r["counts"][k] for r in by_product.values())
             for k in next(iter(by_product.values()))["counts"]}
    rows = [r["scores"] for r in by_product.values() if r["counts"]["triplets"]]
    result = dict(products=len(rows),counts=total,per_product=by_product,descriptive_only=len(rows)<5)
    if rows:
        result["macro"] = {k:mean(r[k] for r in rows) for k in rows[0]}
        result["paired"] = {"aligned-"+k:boot([r["aligned"]-r[k] for r in rows])
                            for k in rows[0] if k!="aligned"}
        if "attend" in rows[0]:
            result["paired"].update({"attend-"+k:boot([r["attend"]-r[k] for r in rows])
                                     for k in ("teacher","aligned","decoy")})
    return result


def run(root,features,truth,output):
    torch.set_num_threads(1)
    rows,index = load_index(root)
    status = parse(features/"complete.json")
    onevision = status.get("tower")=="onevision"
    encoder = "dino" if onevision else status["encoder"]
    if (status["smoke"] or status["queries"]!=len(rows) or status["photo_index_sha256"]!=index
            or digest(root/"heatmaps"/encoder/"sha256.json")!=status["source"]
            or bool(truth)==onevision):
        raise ValueError("Use a complete run and a corresponding truth cache for Qwen only")
    groups = defaultdict(list)
    for r in rows:
        groups[r["product"]].append(r["id"])
    path = root/"evaluation"/"labels.jsonl"
    gold = records(path)
    labels = {r["id"]:r for r in gold}
    if len(labels)!=len(rows) or len(labels)!=len(gold):
        raise ValueError("Nonunique or missing labels")
    results = {k:{} for k in SHOTS}
    for product,ids in sorted(groups.items()):
        name = product+".safetensors"
        if digest(local_path(features,name))!=status["outputs"][name]:
            raise ValueError("Changed cue bank")
        bank = read_tensors(features/name,ids,index)
        chosen = [j for j,key in enumerate(ids) if labels[key]["cohort"]=="remaining" and labels[key]["gt"]==1]
        if not chosen:
            raise ValueError("Expected abnormal queries")
        if onevision:
            area = []
            for i in chosen:
                with Image.open(local_path(root,labels[ids[i]]["mask"])) as im:
                    area.append(coverage(np.asarray(im)))
            area = torch.stack(area)
        else:
            g = read_tensors(local_path(truth,name),ids,index)
            if not g["labels"][chosen].all():
                raise ValueError("Wrong truth cache")
            area = g["coverage"][chosen].flatten(1)
        for mode in SHOTS:
            results[mode][product] = measure(bank,chosen,area,mode)
    report = dict(inputs=status,labels=digest(path),code=digest(Path(__file__)),cohort="remaining",
                  caliper=CALIPER,min_positive=.01,max_negative=1e-6,minimum_logit_exclusive=0,
                  scores={k:aggregate(v) for k,v in results.items()})
    write_json(output,report)
    for name,r in report["scores"].items():
        print(name,r["products"],r["counts"],r.get("macro"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","features","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--truth",type=Path)
    a = p.parse_args()
    run(a.root,a.features,a.truth,a.output)
