"""Per-product retrieval and visible-area AP of finished OneVision feature banks."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from build_visa import digest
from defect_types import dominant_type
from evaluate_budget import measure
from fresh_index import load_index,local_path,write_json
from fresh_scores import SHOTS
from match_onevision import BLOCKS,EXTENT,SIDE,N,intersections,weights,parse
from package_pilot import records
from score_matches import localization_summary,read_tensors,score_types,type_summary,guidance,mixture,mix_summary


@lru_cache(maxsize=32)
def kernel(pixels):
    return weights(intersections(pixels))


def coverage(mask):
    if mask.ndim!=2:
        raise ValueError("Expected a single-channel segmentation mask")
    h,w = mask.shape
    return (kernel(h) @ torch.from_numpy((mask>0).astype(np.float32)) @ kernel(w).T).flatten()


def analyze(root,features,out):
    torch.set_num_threads(2)
    rows,index = load_index(root)
    status = parse(features/"complete.json")
    if (status["smoke"] or status["queries"]!=len(rows) or status["photo_index_sha256"]!=index
            or status["tower"]!="onevision" or status["visible"]!=EXTENT or status["blocks"]!=list(BLOCKS)
            or digest(root/"heatmaps"/"dino"/"sha256.json")!=status["source"]):
        raise ValueError("Inconsistent OneVision run")
    groups = defaultdict(list)
    for r in rows:
        groups[r["product"]].append(r["id"])
    if set(status["outputs"])!={k+".safetensors" for k in groups}:
        raise ValueError("Incomplete feature bank")
    for k,h in status["outputs"].items():
        if digest(local_path(features,k))!=h:
            raise ValueError("Changed feature bank")
    file = root/"evaluation"/"labels.jsonl"
    gold = records(file)
    labels = {r["id"]:r for r in gold}
    if len(labels)!=len(rows) or len(gold)!=len(rows):
        raise ValueError("Mismatched IDs")
    types = {"0.9":{},"1.0":{}}
    localization,trimmed,loads = {},{},{}
    for p,ids in sorted(groups.items()):
        selected = [labels[k] for k in ids]
        a = [j for j,r in enumerate(selected) if r["cohort"]=="pilot"]
        b = [j for j,r in enumerate(selected) if r["cohort"]=="remaining"]
        if len(a)!=16 or len(a)+len(b)+16!=len(ids) or set(a)&set(b):
            raise ValueError("Expected fixed gallery, replication and unseen images")
        bank = read_tensors(features/(p+".safetensors"),ids,index)
        cls = [None]*len(ids)
        truth = []
        for j in a+b:
            r = selected[j]
            if r["gt"]:
                with Image.open(local_path(root,r["mask"])) as im:
                    mask = np.asarray(im)
                cls[j] = dominant_type(p,mask)
                if j in b:
                    truth.append(coverage(mask))
            elif j in b:
                truth.append(torch.zeros(N))
        y = [selected[j]["gt"] for j in b]
        trimmed[p] = dict(images=len(b),abnormal=sum(y),
                          outside=sum(v and t.max().item()==0 for t,v in zip(truth,y)),
                          below_one_percent=sum(v and t.max().item()<.01 for t,v in zip(truth,y)))
        result = {}
        if torch.cat(truth).ge(.01).any():
            for mode in SHOTS:
                scores = {k:list(bank[mode+".maps."+k][b].unbind(0)) for k in ("prior","rank","rank_shift")}
                guidance(scores,bank,b,mode)
                result[mode] = measure(scores,truth,y,slots=1)
        localization[p] = result
        loads[p] = mixture(bank,b)
        for k,table in types.items():
            table[p] = score_types(bank,cls,a,b,float(k))
        print(p,len(b),types["0.9"][p]["counts"],flush=True)
    report = dict(inputs=status,truth_source=digest(file),code=digest(Path(__file__)),gallery="pilot",
                  query="remaining",visible_strip=trimmed,grid=[SIDE,SIDE],
                  localization=localization_summary(localization),mixing=mix_summary(loads),
                  retrieval={k:type_summary(v,BLOCKS) for k,v in types.items()})
    write_json(out,report)
    print(report["localization"]["one"]["paired_ap"],flush=True)
    print(report["retrieval"]["0.9"]["one"]["macro"],flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("root","features","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    a = cli.parse_args()
    analyze(a.root,a.features,a.output)
