"""Compare two scalar experts before trying to interpret a change of channels.

Spatial, displaced and score-only controls have identical source calibrations.
All inputs are frozen before this descriptive test is run.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from analysis_stats import boot
from build_visa import digest
from fresh_index import load_index,local_path,write_json
from fresh_metrics import spatial,top
from fresh_scores import SHOTS,map_name
from match_alignment import parse
from package_pilot import records
from score_matches import read_tensors
from semantic_pilot import discrimination


def calibrated(raw,levels):
    a,b = levels
    if not b>a or raw.ndim!=3 or not torch.isfinite(raw).all():
        raise ValueError("Invalid scores or normal scale")
    return spatial(2*(raw-b)/(b-a))


def combine(a,b):
    if a.ndim!=3 or a.shape!=b.shape or min(a.shape)<1:
        raise ValueError("Maps need the same geometry")
    h,w = a.shape[-2:]
    fields = dict(dino=a,qwen35=b,local=(a+b)/2,shift=(a+b.roll((h//2,w//2),(-2,-1)))/2)
    pooled = {k:top(t) for k,t in fields.items()}
    pooled["late"] = (pooled["dino"]+pooled["qwen35"])/2
    return fields,pooled


def evaluate(a,b,y,coverage):
    fields,pooled = combine(a,b)
    if coverage.shape!=a.shape or not torch.equal(y,coverage.flatten(1).max(1).values>0):
        raise ValueError("Mask registration mismatch")
    fg = coverage>=.01
    use = fg | (coverage<1e-6)
    measure = {k:discrimination(v,y)["auc"] for k,v in pooled.items()}
    patch = {k:discrimination(v[use],fg[use])["ap"] for k,v in fields.items()} if fg.any() else {}
    return dict(n=len(y),abnormal=int(y.sum()),image_auc=measure,patch_ap=patch)


def summary(rows):
    table = {}
    for key in ("image_auc","patch_ap"):
        cells = [r[key] for r in rows if r[key]]
        if not cells:
            continue
        avg = {k:mean(r[k] for r in cells) for k in cells[0]}
        delta = {k:boot([r["local"]-r[k] for r in cells]) for k in avg if k!="local"}
        table[key] = dict(products=len(cells),macro=avg,local_minus=delta)
    return table


def run(root,truth,output):
    torch.set_num_threads(2)
    photos,index = load_index(root)
    labels = {r["id"]:r for r in records(root/"evaluation"/"labels.jsonl")}
    checks = parse(root/"checks.json")
    products = defaultdict(list)
    for row in photos:
        products[row["product"]].append(row["id"])
    codes,hashes = {},{}
    for expert in ("dino","qwen35"):
        path = root/"heatmaps"/expert
        meta = parse(path/"complete.json")
        if (meta["photo_index_sha256"]!=index or meta["encoder"]!=expert
                or digest(path/"complete.json")!=checks["experts"][expert]["complete_sha256"]
                or digest(path/"sha256.json")!=meta["sha256_manifest"]):
            raise ValueError("Mismatched expert snapshot")
        codes[expert] = meta["quantiles"]
        hashes.update(parse(path/"sha256.json"))
    report = dict(photo_index_sha256=index,source_levels=codes,cohort="remaining",products={},summary={})
    for p,ids in sorted(products.items()):
        gold = read_tensors(truth/(p+".safetensors"),ids,index)
        chosen = [i for i,key in enumerate(ids) if labels[key]["cohort"]=="remaining"]
        detail = {}
        for shot in SHOTS:
            scores = []
            for expert in ("dino","qwen35"):
                data = []
                for i in chosen:
                    key = map_name(expert,shot,ids[i])
                    file = local_path(root,key)
                    if digest(file)!=hashes[key]:
                        raise ValueError("Expert scores changed")
                    with np.load(file,allow_pickle=False) as src:
                        data.append(torch.from_numpy(src["raw"]))
                scores.append(calibrated(torch.stack(data),codes[expert][shot]))
            detail[shot] = evaluate(*scores,gold["labels"][chosen],gold["coverage"][chosen])
        report["products"][p] = detail
        print(p,len(chosen),flush=True)
    for shot in SHOTS:
        report["summary"][shot] = summary([v[shot] for v in report["products"].values()])
    write_json(output,report)
    for shot in SHOTS:
        print(shot,{k:v["macro"] for k,v in report["summary"][shot].items()})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("root","truth","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    a = p.parse_args()
    run(a.root,a.truth,a.output)
