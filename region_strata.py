"""Are gains spread over images or concentrated in a few large foregrounds?"""
import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from analysis_stats import rows
from evaluate_budget import raster
from qwen_language import read_rgb
from qwen_source import coverage


def hit_at(scores,mask,k):
    """Expected hit if the top-k boundary cuts an exactly tied group."""
    limit = np.partition(scores,-k)[-k]
    if mask[scores>limit].any():
        return 1.
    tied = scores==limit
    choose = int(k-(scores>limit).sum())
    size = int(tied.sum())
    clean = size-int(mask[tied].sum())
    return 1-comb(clean,choose)/comb(size,choose)


def counts(field,mask,keep):
    score = field[keep]
    gt = mask[keep]
    pos = score>.5
    tp = int((pos & gt).sum())
    stats = dict(false_positive=int((pos&~gt).sum()),true_positive=tp,
                 any_alert=bool(pos.any()),n_pos=int(gt.sum()))
    if gt.any():
        stats.update(recall=tp/int(gt.sum()),hit_alert=tp>0,
                     top_1=hit_at(score,gt,1),top_5=hit_at(score,gt,5))
    return stats


def summarize(observations):
    out = {"images":len(observations)}
    for kind in ("prior","joint","rank"):
        valid = [v[kind] for v in observations]
        keys = sorted(set().union(*(r.keys() for r in valid)))
        out[kind] = {k:mean(r[k] for r in valid if k in r) for k in keys}
    out["images_with_resolvable_positive"] = sum(r["prior"]["n_pos"]>0 for r in observations)
    out["more_true_alerts"] = sum(r["rank"]["true_positive"]>r["prior"]["true_positive"] for r in observations)
    out["fewer_true_alerts"] = sum(r["rank"]["true_positive"]<r["prior"]["true_positive"] for r in observations)
    return out


def assess(a):
    torch.set_num_threads(1)
    boundary = json.loads(a.cutoff.read_text(encoding="utf-8"))["summary"]["foreground_quantiles"]["median"]
    hashes = json.loads((a.index.parent/"pilot_hashes.json").read_text(encoding="utf-8"))
    area = {r["id"]:r["foreground"] for r in hashes["queries"]}
    manifest = {r["id"]:r for r in rows(a.index)}
    fields = json.loads((a.budget/"field_order.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    records = []
    seen = set()
    with np.load(a.budget/"field_scores.npz",allow_pickle=False) as arr:
        for table in fields:
            key,mode = table["id"],table["mode"]
            row = manifest[key]
            if (key,mode) in seen or mode not in ("zero","one"):
                raise ValueError("Repeated evaluation input")
            seen.add((key,mode))
            grid = table["grid"]
            m = coverage(read_rgb(a.images/row["image"]),a.images/row["mask"] if row["mask"] else None,grid)
            y = raster(m,grid).numpy()
            keep = (y>=.01)|(y<1e-6)
            group = "normal" if not row["gt"] else ("small" if area[key]<=boundary else "large")
            record = dict(id=key,area=area[key],group=group,mode=mode)
            for method,f in table["fields"].items():
                record[method] = counts(arr[f],y>=.01,keep)
            records.append(record)
            groups[mode+"_"+group].append(record)
            if row["gt"]:
                groups[mode+"_all_defects"].append(record)
    if len(records)!=2*len(manifest):
        raise ValueError("Missing images")
    summary = {k:summarize(v) for k,v in groups.items()}
    return dict(area_cutoff=boundary,summary=summary,rows=records)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index","images","budget","cutoff","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    result = assess(a)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    for name,v in sorted(result["summary"].items()):
        print(name,v["images"],v["images_with_resolvable_positive"],
              "more true alerts",v["more_true_alerts"],"fewer",v["fewer_true_alerts"])
