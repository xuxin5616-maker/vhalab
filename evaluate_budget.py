"""Check exact score-conserving shifts with disjoint queries and held-out masks.

The optional gallery fields use the *native*, pre-merger visual grid. They are
kept separate from both experts' scores and all model input manifests.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from analysis_stats import boot
from budget_control import corrected, neighbors
from evaluate_gate import image_tail, tokens
from fusion_eval import load_gate, maps_for
from qwen_language import read_rgb
from qwen_source import coverage
from semantic_pilot import discrimination
from task_alignment import descriptor
from visa_experts import fingerprint, load_pilot


STABLE = ("rank","rank_shift","rank_joint","rank_knn")


def raster(field,grid):
    _,h,w = grid
    return field.reshape(h//2,w//2,2,2).permute(0,2,1,3).reshape(h,w)


def measure(predictions, truth, labels,slots=4):
    y = torch.cat(truth)
    keep = (y>=.01)|(y<1e-6)
    fg = y>=.01
    before = torch.cat(predictions["prior"])>0
    out = {}
    for key,arr in predictions.items():
        s = torch.cat(arr)
        mask = s>0
        if key in STABLE:
            for row,prior in zip(arr,predictions["prior"]):
                lhs = row.reshape(-1,slots).sort(0).values
                rhs = prior.reshape(-1,slots).sort(0).values
                if not torch.equal(lhs,rhs):
                    raise AssertionError("Per-image or per-slot score distribution changed")
        image = torch.stack([image_tail(v.double()) for v in arr])
        stats = dict(ap=discrimination(s[keep],fg[keep])["ap"],
                     auc=discrimination(image,torch.tensor(labels))["auc"],
                     positive=int(fg.sum()),valid=int(keep.sum()),cells=len(y),
                     alerts=int(mask.sum()),ignored_alerts=int((mask&~keep).sum()),
                     fp=int((mask&~fg&keep).sum()),miss=int((~mask&fg).sum()),
                     lost=int((before&~mask&fg).sum()),recovered=int((~before&mask&fg).sum()),
                     removed_fp=int((before&~mask&~fg&keep).sum()),new_fp=int((~before&mask&~fg&keep).sum()),
                     changed_calls=int((before!=mask).sum()),
                     changed_scores=int((s!=torch.cat(predictions["prior"])).sum()))
        if key in STABLE and stats["auc"]!=out["prior"]["auc"]:
            raise AssertionError("Ranking control altered the top-1% image AUC")
        out[key] = stats
    return out


def summarize(products):
    out = {}
    for key in products[0]["methods"]:
        columns = [r["methods"][key] for r in products]
        base = [r["methods"]["prior"] for r in products]
        stats = {k:(mean if k in ("ap","auc") else sum)(r[k] for r in columns) for k in columns[0]}
        stats["vs_prior"] = boot([a["ap"]-b["ap"] for a,b in zip(columns,base)])
        if key=="rank":
            stats["vs_misaligned_correction"] = boot(
                [r["methods"]["rank"]["ap"]-r["methods"]["rank_shift"]["ap"] for r in products])
            stats["vs_pure_distance"] = boot(
                [r["methods"]["rank"]["ap"]-r["methods"]["rank_knn"]["ap"] for r in products])
        out[key] = stats
    return out


def verify_cohorts(here,old):
    a,b = [json.loads(f.read_text(encoding="utf-8")) for f in (here,old)]
    support = lambda r:{s["product"]:s["sha256"] for s in r["support"]}
    count = [len(t["queries"]) for t in (a,b)]
    if support(a)!=support(b) or len(support(a))!=12 or count!=[192,192]:
        raise ValueError("Not the matched discovery and replication cohorts")
    for key in ("id","sha256"):
        if len({r[key] for t in (a,b) for r in t["queries"]})!=sum(count):
            raise ValueError("Overlapping query ids or duplicate RGB pixels")
    return dict(shared_train_references=len(support(a)),distinct_queries=sum(count),shared_queries=0)


@torch.no_grad()
def main(a):
    torch.set_num_threads(a.threads)
    if a.output.exists():
        raise FileExistsError("Use a new output folder")
    out = dict()
    if a.previous is not None:
        out["cohorts"] = verify_cohorts(a.index.parent/"pilot_hashes.json",a.previous)
    gate,_,cfg = load_gate(a.gate,"cpu")
    info = json.loads((a.baseline/"config.json").read_text(encoding="utf-8"))
    if info["model_config_sha256"]!=cfg["model_config"] or info["args"]["pixels"]!=cfg["pixels"]:
        raise ValueError("Mismatch in vision model or resolution")
    root = a.baseline/"views"
    pack = defaultdict(lambda:defaultdict(list))
    frames,records = {},[]
    for product,rows in sorted(load_pilot(a.index).items()):
        if info["query_order"][product]!=fingerprint(rows):
            raise ValueError("Wrong cache order")
        rgb = [tokens(root/(product+"_"+str(i)+".safetensors")) for i in range(len(rows))]
        support = tokens(root/(product+"_support.safetensors"))[0]
        for mode in ("zero","one"):
            diffs = [neighbors(x,grid,support if mode=="one" else None) for x,grid in rgb]
            for folder in a.experts:
                maps,name = maps_for(folder,product,rows,mode)
                pred = defaultdict(list)
                for i,(x,grid) in enumerate(rgb):
                    desc = descriptor(maps[i],grid)
                    ref = diffs[i] if mode=="one" else torch.zeros_like(x)
                    result = corrected(gate,x,desc,ref,grid,distance=diffs[i])
                    for k,v in result.items():
                        pred[k].append(v)
                    if a.fields and name==cfg["expert"]:
                        fields = {}
                        for k in ("prior","joint","rank"):
                            key = str(len(frames))
                            frames[key] = raster(result[k].sigmoid(),grid).numpy()
                            fields[k] = key
                        records.append(dict(id=rows[i]["id"],mode=mode,fields=fields,grid=grid))
                if folder==a.experts[0] and mode=="zero":
                    truth = [coverage(read_rgb(a.images/r["image"]),a.images/r["mask"] if r["mask"] else None,
                                      rgb[i][1]) for i,r in enumerate(rows)]
                table = measure(pred,truth,[r["gt"] for r in rows])
                pack[name][mode].append(dict(product=product,methods=table))
        print("Matched distributions verified",product,flush=True)
    out["experts"] = {}
    for enc,modes in pack.items():
        out["experts"][enc] = {}
        for mode,products in modes.items():
            avg = summarize(products)
            out["experts"][enc][mode] = dict(summary=avg,products=products)
            print(enc,mode,{k:round(t["ap"],5) for k,t in avg.items()})
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    if a.fields:
        if not frames:
            raise ValueError("Include the source expert to export fields")
        np.savez_compressed(a.output/"field_scores.npz",**frames)
        (a.output/"field_order.json").write_text(json.dumps(records,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("index","images","gate","baseline","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--experts",nargs="+",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--previous",type=Path,help="Require query disjointness from this prior pixel audit")
    parser.add_argument("--fields",action="store_true",help="Export diagnostic score maps for offline review")
    main(parser.parse_args())
