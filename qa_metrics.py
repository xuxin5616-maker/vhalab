"""Compute image-level metrics without treating multiple prompts as independent images."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from semantic_pilot import discrimination


def metrics(rows):
    d = {"n":len(rows), "choice_accuracy":mean(r["correct"] for r in rows),
         "first_valid":mean(r["top1"] is not None for r in rows),
         "first_accuracy":mean(r["top1"] == r["target"] for r in rows),
         "option_mass":mean(r["option_mass"] for r in rows)}
    if all(r["margin"] is not None for r in rows):
        if any((r["target"] == r["yes"]) != bool(r["gt"]) for r in rows):
            raise ValueError("Label and answer polarity disagree")
        y = torch.tensor([r["gt"] for r in rows], dtype=torch.bool)
        m = torch.tensor([r["margin"] for r in rows], dtype=torch.double)
        d["yes_rate"] = mean(r["choice"] == r["yes"] for r in rows)
        d["outside_binary"] = sum(r["choice"] not in (r["yes"], r["no"]) for r in rows)
        if y.any() and not y.all():
            d["auc"] = discrimination(m, y)["auc"]
            d["tpr"] = mean(r["choice"] == r["yes"] for r in rows if r["gt"])
            d["tnr"] = mean(r["choice"] == r["no"] for r in rows if not r["gt"])
            d["bacc"] = (d["tpr"]+d["tnr"])/2
            d["positive_minus_negative_margin"] = float(m[y].mean()-m[~y].mean())
    return d


def aggregate(rows):
    by_method, unique = defaultdict(list), {}
    for r in rows:
        sig = (r["method"], r["shots"], r["task"], r["id"], r["qi"])
        if sig in unique:
            raise ValueError("Duplicate observation")
        unique[sig] = r
        by_method[sig[:3]].append(r)
    results = []
    for (method, n, task), items in sorted(by_method.items()):
        products = sorted({x["product"] for x in items})
        splits = {p:metrics([r for r in items if r["product"]==p]) for p in products}
        shared = set.intersection(*(set(v) for v in splits.values())) - {"n", "outside_binary"}
        macro = {k:mean(t[k] for t in splits.values()) for k in sorted(shared)}
        out = dict(method=method, shots=n, task=task, total=metrics(items), macro=macro, products=splits)
        if method != "rgb" and ("rgb", n, task) in by_method:
            old = [unique[("rgb",n,task,r["id"],r["qi"])] for r in items]
            if len(by_method[("rgb",n,task)]) != len(items):
                raise ValueError("Missing counterfactual observations")
            out["corrected"] = sum(b["correct"] and not a["correct"] for a,b in zip(old,items))
            out["harmed"] = sum(a["correct"] and not b["correct"] for a,b in zip(old,items))
            if all(r["margin"] is not None for r in items):
                changes = [(b["margin"]-a["margin"])*(2*b["gt"]-1) for a,b in zip(old,items)]
                out["signed_margin_gain"] = mean(changes)
                out["mean_abs_change"] = mean(abs(x) for x in changes)
        results.append(out)
    return results


def summarize(root):
    done = json.loads((root/"complete.json").read_text(encoding="utf-8"))
    with (root/"predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if not rows or len(rows) != done["records"]:
        raise ValueError("Incomplete prediction file")
    results = aggregate(rows)
    contents = json.dumps(results, indent=2, allow_nan=False)
    path = root/"metrics.json"
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            f.write(contents)
    elif path.read_text(encoding="utf-8") != contents:
        raise ValueError("A different summary already exists")
    for r in results:
        print(r["method"], r["shots"], r["task"], r["total"]["n"],
              {k:round(v, 5) for k,v in r["macro"].items() if k in ("choice_accuracy","auc","first_valid","yes_rate")})
    return results


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    summarize(parser.parse_args().path)
