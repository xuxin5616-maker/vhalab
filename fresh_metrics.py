"""Raw image ranks, common-grid patch AP and fixed source-threshold diagnostics.

The full test split contains the two small development cohorts. A separate
report uses only the remaining photos to avoid reusing either small cohort.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.torch import save_file
import torch

from analysis_stats import boot
from fresh_index import load_index,local_path,write_json
from fresh_scores import SHOTS,map_name
from package_pilot import records
from semantic_pilot import discrimination
from visa_experts import mask_coverage


def overlap(n,m):
    """Cell-average weights. Rows sum to one even when grids do not divide."""
    u = torch.arange(n+1,dtype=torch.float64)/n
    v = torch.arange(m+1,dtype=torch.float64)/m
    a = torch.maximum(v[:-1,None],u[None,:-1])
    b = torch.minimum(v[1:,None],u[None,1:])
    return ((b-a).clamp_min(0)*m).float()


def spatial(x,side=24):
    h,w = x.shape[-2:]
    return overlap(h,side) @ x @ overlap(w,side).T


def top(scores):
    flat = scores.flatten(1)
    return flat.topk((flat.size(1)+99)//100,dim=1).values.mean(1)


def evaluate(raw,scaled,gt,labels):
    if raw.shape[0]!=len(labels) or scaled.shape!=raw.shape or gt.shape[0]!=len(labels):
        raise ValueError("Map/ground-truth shape mismatch")
    image_metrics = discrimination(top(raw),labels)
    positive,negative = gt.ge(.01),gt.lt(1e-6)
    valid = positive|negative
    patch = discrimination(spatial(raw)[valid],positive[valid]) if positive.any() else None
    pred = spatial(scaled).ge(.5)
    y = labels.bool()
    fp = int((pred & negative).sum())
    fn = int((~pred & positive).sum())
    bad_alerts = int((pred[~y].flatten(1).any(1)).sum())
    hits = int((pred & positive).flatten(1).any(1).sum())
    return dict(image_auc=image_metrics["auc"],image_ap=image_metrics["ap"],
                patch_ap=patch["ap"] if patch else None,patch_auc=patch["auc"] if patch else None,
                images=len(y),anomalies=int(y.sum()),normal_alerts=bad_alerts,localized_anomalies=hits,
                positive=int(positive.sum()),negative=int(negative.sum()),fp=fp,fn=fn,
                positive_empty=int((~positive.flatten(1).any(1)&y).sum()))


def summarize(results):
    out = {}
    for key in ("image_auc","image_ap","patch_ap","patch_auc"):
        v = [r[key] for r in results if r[key] is not None]
        out[key] = mean(v) if v else None
        out[key+"_products"] = len(v)
    for key in ("images","anomalies","normal_alerts","localized_anomalies","positive","negative","fp","fn","positive_empty"):
        out[key] = sum(r[key] for r in results)
    return out


def run(root,out,experts=None):
    torch.set_num_threads(2)
    if out.exists():
        raise FileExistsError("Choose a new statistics directory")
    rows,index = load_index(root)
    if not experts:
        checks = json.loads((root/"checks.json").read_text(encoding="utf8"))
        experts = list(checks["experts"])
    groups = defaultdict(list)
    gold = {q["id"]:q for q in records(root/"evaluation"/"labels.jsonl")}
    for row in rows:
        groups[row["product"]].append(row)
    checks = {}
    for expert in experts:
        if expert not in ("dino","rn18","texture","qwen35","siglip"):
            raise ValueError(expert)
        info = json.loads((root/"heatmaps"/expert/"complete.json").read_text(encoding="utf8"))
        if info["photo_index_sha256"]!=index or info["maps"]!=len(rows)*2:
            raise ValueError("Incomplete or unregistered expert")
        checks[expert] = info["weights"]
    out.mkdir(exist_ok=False,parents=True)
    (out/"truth").mkdir()
    details,img = [],[]
    for product,group in sorted(groups.items()):
        y = torch.tensor([gold[r["id"]]["gt"] for r in group],dtype=torch.bool)
        truth = torch.stack([mask_coverage(dict(image=r["image"],mask=gold[r["id"]]["mask"]),root) for r in group])
        ids = [r["id"] for r in group]
        if not torch.equal(y,truth.flatten(1).amax(1)>0):
            raise ValueError("A ground truth mask lost all foreground")
        save_file(dict(coverage=truth,labels=y),str(out/"truth"/(product+".safetensors")),
                  metadata={"ids":json.dumps(ids),"index":index})
        cohorts = {c:torch.tensor([gold[i]["cohort"]==c for i in ids]) for c in ("pilot","replication","remaining")}
        cohorts["all"] = torch.ones_like(y)
        if sum(int(v.sum()) for k,v in cohorts.items() if k!="all")!=len(ids):
            raise ValueError("Not a partition")
        for name in experts:
            for mode in SHOTS:
                raw,scaled = [],[]
                for qid in ids:
                    with np.load(local_path(root,map_name(name,mode,qid)),allow_pickle=False) as f:
                        raw.append(torch.from_numpy(f["raw"]))
                        scaled.append(torch.from_numpy(f["score"]))
                raw,scaled = torch.stack(raw),torch.stack(scaled)
                for qid,value in zip(ids,top(raw).tolist()):
                    item=gold[qid]
                    img.append(dict(id=qid,product=product,cohort=item["cohort"],gt=item["gt"],
                                    expert=name,shot=mode,top_distance=value))
                for cohort,sel in cohorts.items():
                    stats = evaluate(raw[sel],scaled[sel],truth[sel],y[sel])
                    details.append(dict(product=product,cohort=cohort,expert=name,shot=mode,**stats))
        print("Measured",product,len(ids),flush=True)
    report = {"index_sha256":index,"weights":checks,"summaries":{},"differences":{}}
    for cohort in ("pilot","replication","remaining","all"):
        summary = report["summaries"][cohort] = {}
        diff = report["differences"][cohort] = {}
        for expert in experts:
            by_shot = {k:[r for r in details if r["expert"]==expert and r["cohort"]==cohort and r["shot"]==k]
                       for k in SHOTS}
            summary[expert] = {k:summarize(by_shot[k]) for k in SHOTS}
            diff[expert] = {}
            for metric in ("image_auc","patch_ap"):
                delta = []
                for a,b in zip(by_shot["one"],by_shot["zero"]):
                    if a["product"]!=b["product"]:
                        raise ValueError("Unpaired product")
                    if a[metric] is not None and b[metric] is not None:
                        delta.append(a[metric]-b[metric])
                diff[expert][metric] = boot(delta) if delta else None
    for name,lines in [("by_product",details),("image_scores",img)]:
        with (out/(name+".csv")).open("x",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
    write_json(out/"report.json",report)
    for expert,stats in report["summaries"]["remaining"].items():
        print(expert,{k:[round(v["image_auc"],4),round(v["patch_ap"],4)] for k,v in stats.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--experts",nargs="+")
    a = p.parse_args()
    run(a.root,a.output,a.experts)
