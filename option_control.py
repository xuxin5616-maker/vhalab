"""Compare the same MMAD options on the same images for every intervention.

Each question's independently normalized correct-option log probability is
diagnostic only. Full-vocabulary validity is measured separately.
"""
import argparse
from collections import defaultdict
import json
from math import exp,log
from pathlib import Path
from statistics import mean

from analysis_stats import boot, completed


def correct_logp(item):
    x = item["logits"]
    mx = max(x.values())
    return (x[item["target"]]-mx)-log(sum(exp(v-mx) for v in x.values()))


def contrast(items,base):
    changes,by_product = [],defaultdict(lambda:defaultdict(list))
    if set(items)!=set(base) or not base:
        raise ValueError("Unequal sets of questions")
    for k in sorted(items):
        a,b = items[k],base[k]
        if (a["target"]!=b["target"] or set(a["logits"])!=set(b["logits"]) or
                any(a[q]!=b[q] for q in ("gt","product","image_grid"))):
            raise ValueError("Different questions or images")
        delta = dict(accuracy=float(a["correct"])-float(b["correct"]),
                     log_probability=correct_logp(a)-correct_logp(b),
                     valid=float(a["top1"] is not None)-float(b["top1"] is not None))
        changes.append(delta)
        by_product[a["product"]][a["id"]].append(delta)
    macro = {}
    for field in changes[0]:
        macro[field] = boot([mean(mean(x[field] for x in image) for image in imgs.values())
                             for imgs in by_product.values()])
    return dict(n=len(items),distinct_images=sum(len(p) for p in by_product.values()),
                corrected=sum(x["accuracy"]>0 for x in changes),harmed=sum(x["accuracy"]<0 for x in changes),
                macro=macro)


def evaluate(rows):
    groups = defaultdict(lambda:defaultdict(dict))
    for row in rows:
        if not row["task"].startswith("mmad/"):
            continue
        method = groups[row["task"],row["shots"]][row["method"]]
        key = row["id"],row["qi"]
        if key in method:
            raise ValueError("Repeated QA result")
        method[key] = row
    if not groups:
        raise ValueError("MMAD results required")
    results = []
    for (task,shots),group in sorted(groups.items()):
        for a,b in [("joint","rgb"),("joint","shift"),("raw","rgb"),("contrast","raw"),
                    ("contrast","rgb"),("contrast","contrast_shift"),("contrast","toward"),
                    ("rank","raw"),("rank","rank_shift"),("contrast_rank","contrast"),
                    ("contrast_rank","contrast_rank_shift"),("match","rgb"),("match","wrong"),
                    ("match","shift"),("match","opposite"),("match","visual"),("joint","linear"),
                    ("joint","vision"),("joint","pooled"),("joint","six"),("joint","neutral"),("joint","no_diff"),
                    ("joint","channel_shift"),("joint","appearance_shift"),("joint","opposite")]:
            if a in group and b in group:
                results.append(dict(task=task,shots=shots,method=a,baseline=b,**contrast(group[a],group[b])))
    if not results:
        raise ValueError("No paired methods found")
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    summary = evaluate(completed(a.run))
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    for r in summary:
        print(r["shots"],r["task"],r["method"],"vs",r["baseline"],r["n"],
              "corrected",r["corrected"],"harmed",r["harmed"],
              "dLogP",round(r["macro"]["log_probability"]["mean"],5))
