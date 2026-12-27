"""Pair v0 with its exact label-order reversal on the same images and methods."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from analysis_stats import auc, boot, completed


def compare(source, reverse):
    ref = {(r["id"],r["shots"],r["method"]):r for r in source if r["task"]=="v0"}
    pairs = defaultdict(list)
    seen = set()
    for r in reverse:
        if r["task"]!="reverse":
            continue
        key = r["id"],r["shots"],r["method"]
        if key in seen:
            raise ValueError("Duplicate reverse observation")
        seen.add(key)
        a = ref[key]
        if (r["gt"]!=a["gt"] or r["yes"]!="B" or a["yes"]!="A" or
                r["image_grid"]!=a["image_grid"] or a["product"]!=r["product"]):
            raise ValueError("Unmatched order intervention")
        pairs[(r["shots"],r["method"])].append((a,r))
    if not pairs:
        raise ValueError("No reverse questions")
    return [stats(k,p) for k,p in sorted(pairs.items())]


def stats(key,pairs):
    by_product = {}
    for p in sorted({a["product"] for a,_ in pairs}):
        subset = [(a,b) for a,b in pairs if a["product"]==p]
        first = [a["margin"] for a,_ in subset]
        flipped = [b["margin"] for _,b in subset]
        s = [(x+y)/2 for x,y in zip(first,flipped)]
        labels = [a["gt"] for a,_ in subset]
        by_product[p] = dict(
            v0_auc=auc(first,labels), reverse_auc=auc(flipped,labels), sym_auc=auc(s,labels),
            v0_accuracy=mean(a["correct"] for a,_ in subset),
            reverse_accuracy=mean(b["correct"] for _,b in subset),
            sym_accuracy=mean(.5 if v==0 else float((v>0)==bool(y)) for v,y in zip(s,labels)),
            yes_rate=mean(v>0 for v in s),
            same_letter=mean(a["choice"]==b["choice"] for a,b in subset),
            same_meaning=mean((x>0)==(y>0) for x,y in zip(first,flipped)),
            letter_component=mean((x-y)/2 for x,y in zip(first,flipped)),
            oriented_component=mean(s),
            both_free_valid=mean(a["top1"] is not None and b["top1"] is not None for a,b in subset))
    macro = {k:mean(r[k] for r in by_product.values()) for k in next(iter(by_product.values()))}
    ci = boot([r["sym_auc"]-r["v0_auc"] for r in by_product.values()])
    return dict(shots=key[0],method=key[1],n=len(pairs),macro=macro,sym_minus_v0=ci,products=by_product)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base","reverse","output"):
        p.add_argument("--"+k,type=Path,required=True)
    args = p.parse_args()
    data = compare(completed(args.base),completed(args.reverse))
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    for r in data:
        print(r["shots"],r["method"],r["n"],{k:round(v,4) for k,v in r["macro"].items()})
