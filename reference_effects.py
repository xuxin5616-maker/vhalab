"""Audit the two diagonal replays, then summarize paired H x D x V effects."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import mean

from analysis_stats import boot,completed
from fresh_index import write_json
from paired_answers import measure,table
from source_thresholds import midpoints,metrics


CELLS = tuple("".join(key) for key in product("01",repeat=3))
METRICS = ("acc","auc","fpr","fnr","bias","separation","adjusted_acc")


def blocks(data,old):
    """Fail closed on missing arms, mismatched images or a different RGB control."""
    src = table([r for r in old if r["task"]=="v0" and r["method"] in ("joint","shift","rgb")])
    bank = table(data)
    expected = {(s,k,"v0") for s in (0,1) for k in ["rgb"]+
                [m+h+d for m in ("joint","shift") for h,d in product("01",repeat=2)]}
    if set(bank)!=expected or len(src)!=6:
        raise ValueError("An arm of the reference design is missing")
    ids = set(src[0,"rgb","v0"])
    if not ids or any(set(row)!=ids for row in list(src.values())+list(bank.values())):
        raise ValueError("Unmatched images")
    diagnostic = {}
    for (s,method,_),rows in sorted(src.items()):
        new = bank[s,method if method=="rgb" else method+str(s)*2,"v0"]
        key = f"{s}_{method}"
        n,maxerr = 0,0.
        for i,r in rows.items():
            z = new[i]
            if any(z[k]!=r[k] for k in ("image_grid","product","gt","target","yes","no")):
                raise ValueError("Incompatible endpoints")
            if method=="rgb" and z["logits"]!=r["logits"]:
                raise ValueError("Changed original baseline")
            n += z["choice"]!=r["choice"]
            maxerr = max(maxerr,abs(z["margin"]-r["margin"]))
        diagnostic[key] = dict(changed_choices=n,maximum_margin_change=maxerr)
    return bank,diagnostic


def cell_metrics(rows,center):
    products = sorted({r["product"] for r in rows.values()})
    groups = {}
    for p in products:
        items = {k:r for k,r in rows.items() if r["product"]==p}
        v = measure(items)
        v.update(fpr=1-v["tnr"],fnr=1-v["tpr"])
        v["adjusted_acc"] = metrics([(r["margin"],r["gt"]) for r in items.values()],center)["accuracy"]
        groups[p] = v
    return dict(products=groups,macro={k:mean(v[k] for v in groups.values()) for k in METRICS},
                **{k:sum(v[k] for v in groups.values()) for k in ("fp","fn","n")})


def contrasts(cells,metrics=METRICS):
    """For each product, average differences over the other two binary variables."""
    products = sorted(cells["000"]["products"])
    results = {}
    for axes in ("H","D","V","HD","HV","DV","HDV"):
        weights = {k:1. for k in CELLS}
        for key in CELLS:
            for axis in axes:
                weights[key] *= 1 if key["HDV".index(axis)]=="1" else -1
        scale = 2**(len(axes)-3)
        results[axes] = {m:boot([scale*sum(weights[k]*cells[k]["products"][p][m]
                               for k in CELLS) for p in products]) for m in metrics}
    return results


def analyze(data,old,centers):
    bank,replay = blocks(data,old)
    report = {"design":"H detector, D adapter difference, V visible normal and prompt",
              "replay":replay,"centers":centers,"methods":{}}
    for method in ("rgb","joint","shift"):
        cells = {}
        for cell in CELLS:
            h,d,v = cell
            values = bank[int(v),method if method=="rgb" else method+h+d,"v0"]
            cells[cell] = cell_metrics(values,centers[v+"_rgb"])
        report["methods"][method] = dict(cells=cells,effects=contrasts(cells))
    return report


def summarize(report):
    print("H=score D=diff V=prompt. FP FN Acc AUC source-centered-Acc [%] mean-margin")
    print("Diagonal replay, changed choices/max delta",
          " ".join(k+"="+str(v["changed_choices"])+"/"+str(round(v["maximum_margin_change"],4))
                   for k,v in report["replay"].items()))
    for method in ("rgb","joint","shift"):
        m = report["methods"][method]
        for k in (CELLS if method=="joint" else ("000","111")):
            cell = m["cells"][k]
            v = cell["macro"]
            print(method,k,cell["fp"],cell["fn"],*(f"{v[x]*100:.2f}" for x in ("acc","auc","adjusted_acc")),
                  f"{v['bias']:.3f}")
        if method=="joint":
            for axis in ("H","D","V"):
                print("Marginal",axis,*(" ".join([x]+[f"{m['effects'][axis][x][f]*100:+.2f}"
                      for f in ("mean","low","high")]) for x in ("auc","fpr","fnr")))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","maps","base","run","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    cfg,old = [json.loads((q/"config.json").read_text(encoding="utf8")) for q in (a.run,a.base)]
    if (any(cfg[k]!=old[k] for k in ("model_config_sha256","query_order","version","index_sha256","pair_native"))
        or any(cfg["args"][k]!=old["args"][k] for k in ("model","pixels","index","maps","reuse","gate","images"))):
        raise ValueError("Study does not match original intervention")
    result = analyze(completed(a.run),completed(a.base),midpoints(a.source,a.maps))
    write_json(a.output,result)
    summarize(result)
