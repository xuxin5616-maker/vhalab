"""Paired detection evaluation, by product, shot count, and answer ordering.

Read finished prediction files only. Keep choice accuracy, score discrimination
and unrestricted first-token accuracy separate. The detector-only and late
fusion controls never enter the inputs of the vision tower or the language model.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from analysis_stats import auc,boot,completed,image_evidence
from fresh_index import write_json


def table(items):
    data = defaultdict(dict)
    common = {}
    for r in items:
        if r["task"] not in {"v0","reverse"}:
            continue
        shots,method,key = r["shots"],r["method"],r["id"]
        cell = (shots,method,r["task"])
        sig = (r["product"],r["gt"],r["image_grid"])
        if key in data[cell] or common.setdefault(key,sig)!=sig:
            raise ValueError("Repeated or incompatible answer")
        if (shots not in (0,1) or r["yes"]!=("A" if r["task"]=="v0" else "B") or
                r["target"]!=(r["yes"] if r["gt"] else r["no"]) or
                r["choice"] not in (r["yes"],r["no"]) or r["correct"]!=(r["choice"]==r["target"])):
            raise ValueError("Question polarity or output mismatch")
        data[cell][key] = r
    if not data or not any(m=="rgb" and k=="v0" for _,m,k in data):
        raise ValueError("Missing original RGB control")
    for (shots,m,t),rows in list(data.items()):
        if rows.keys()!=data[shots,"rgb",t].keys() or rows.keys()!=data[shots,m,"v0"].keys():
            raise ValueError("Methods do not use identical images")
    return data


def measure(rows,reverse=None):
    ids = sorted(rows)
    s = [rows[k] for k in ids]
    y = [v["gt"] for v in s]
    d = [v["margin"] for v in s]
    chosen = [int(v["choice"]==v["yes"]) for v in s]
    ans = dict(n=len(s),auc=auc(d,y),acc=mean(v["correct"] for v in s),
               first=mean(v["top1"]==v["target"] for v in s),valid=mean(v["top1"] is not None for v in s),
               tpr=mean(p for p,g in zip(chosen,y) if g),tnr=mean(1-p for p,g in zip(chosen,y) if not g),
               separation=mean(m for m,g in zip(d,y) if g)-mean(m for m,g in zip(d,y) if not g),
               bias=mean(d),fp=sum(p and not g for p,g in zip(chosen,y)),fn=sum(not p and g for p,g in zip(chosen,y)))
    if reverse is not None:
        b = [reverse[k] for k in ids]
        z = [(a["margin"]+r["margin"])/2 for a,r in zip(s,b)]
        ans.update(sym_auc=auc(z,y),sym_acc=mean(.5 if m==0 else float((m>0)==bool(g)) for m,g in zip(z,y)),
                   reverse_auc=auc([v["margin"] for v in b],y),reverse_acc=mean(v["correct"] for v in b),
                   agreement=mean((v["choice"]==v["yes"])==(a["choice"]==a["yes"]) for v,a in zip(s,b)))
    return ans


def compare(data):
    """Paired intervals resample products, not prompt variants or pixels."""
    cells = table(data)
    result = []
    for shots,method,t in sorted(cells):
        if t!="v0":
            continue
        query = cells[shots,method,t]
        rev = cells.get((shots,method,"reverse"))
        groups = sorted({x["product"] for x in query.values()})
        by_product = {p:measure({k:r for k,r in query.items() if r["product"]==p},rev) for p in groups}
        macro = {k:mean(r[k] for r in by_product.values()) for k in next(iter(by_product.values()))
                 if k not in {"fp","fn","n"}}
        paired = {}
        for baseline in ["rgb","wrong","shift","raw","visual","linear","vision","rank_shift","opposite","neutral","pooled","six",
                         "mispaired","heat_only","channel_shift","appearance_shift","identity","no_heat","no_diff","constant"]:
            base = cells.get((shots,baseline,t))
            if not base or baseline==method:
                continue
            rev_base = cells.get((shots,baseline,"reverse"))
            other = {p:measure({k:r for k,r in base.items() if r["product"]==p},rev_base) for p in groups}
            metrics = ["auc","acc","tpr","tnr","separation","bias"]
            if rev is not None and rev_base is not None:
                metrics.extend(["sym_auc","sym_acc"])
            intervals = {k:boot([by_product[p][k]-other[p][k] for p in groups]) for k in metrics}
            corrected = [k for k in query if query[k]["correct"] and not base[k]["correct"]]
            harmed = [k for k in query if not query[k]["correct"] and base[k]["correct"]]
            changes = dict(recovered=sum(query[k]["gt"] for k in corrected),
                           prevented_fp=sum(1-query[k]["gt"] for k in corrected),
                           new_fn=sum(query[k]["gt"] for k in harmed),new_fp=sum(1-query[k]["gt"] for k in harmed))
            paired[baseline] = dict(delta=intervals,corrected=len(corrected),harmed=len(harmed),**changes)
        result.append(dict(shots=shots,method=method,total=measure(query,rev),macro=macro,
                           products=by_product,paired=paired))
    return result


def controls(index,expert,items):
    cells = table(items)
    result = []
    for shots,mode in enumerate(("zero","one")):
        if (shots,"rgb","v0") not in cells:
            continue
        evidence = image_evidence(index,expert,mode)
        rows = cells[shots,"rgb","v0"]
        by_product = {}
        for p in sorted({v["product"] for v in rows.values()}):
            subset = [v for v in rows.values() if v["product"]==p]
            y = [r["gt"] for r in subset]
            late = [r["margin"]+evidence[r["id"]][1] for r in subset]
            by_product[p] = dict(detector=auc([evidence[r["id"]][0] for r in subset],y),
                                 rgb=auc([r["margin"] for r in subset],y),late=auc(late,y),
                                 late_acc=mean(float((m>0)==bool(t)) for m,t in zip(late,y)))
        result.append(dict(shots=shots,products=by_product,macro={k:mean(r[k] for r in by_product.values())
                            for k in next(iter(by_product.values()))}))
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--reverse",type=Path)
    p.add_argument("--maps",type=Path)
    p.add_argument("--index",type=Path)
    a = p.parse_args()
    source = completed(a.run)
    if a.reverse is not None:
        source.extend(r for r in completed(a.reverse) if r["task"]=="reverse")
    result = dict(answers=compare(source))
    if a.maps is not None:
        if not a.index:
            raise ValueError("Index is required for detector comparison")
        result["controls"] = controls(a.index,a.maps,source)
    write_json(a.output,result)
    for r in result["answers"]:
        print(r["shots"],r["method"],"acc,auc",round(r["macro"]["acc"],5),round(r["macro"]["auc"],5),
              "FP,FN",r["total"]["fp"],r["total"]["fn"])
