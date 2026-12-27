"""Paired 2×2 ablation: one normal at the expert/gate and at the LM independently."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from analysis_stats import auc, boot, completed


def compare(base,expert,language):
    def select(rows,shot):
        chosen = {}
        for r in rows:
            if r["task"]=="v0" and r["shots"]==shot and r["method"] in {"rgb","joint","shift"}:
                key = r["id"],r["method"]
                if key in chosen:
                    raise ValueError("Duplicate condition")
                chosen[key] = r
        return chosen
    cells = {"E0V0":select(base,0),"E1V1":select(base,1),
             "E1V0":select(expert,0),"E0V1":select(language,1)}
    keys = set(cells["E1V0"])
    if not keys or keys!=set(cells["E0V1"]) or any(keys-set(v) for v in cells.values()):
        raise ValueError("Need the same queries for both crossed interventions")
    ids = {k[0] for k in keys}
    if len(keys)!=len(ids)*3:
        raise ValueError("Missing control or method")
    rows = defaultdict(list)
    for key in sorted(keys):
        group = [v[key] for v in cells.values()]
        if len({(r["gt"],r["product"],r["target"],tuple(r["image_grid"])) for r in group})!=1:
            raise ValueError("Query identity, answer or grid changed")
        for name,values in cells.items():
            r = values[key]
            if key[1]=="rgb" and r["logits"]!=cells["E0V0" if name[-1]=="0" else "E1V1"][key]["logits"]:
                raise ValueError("RGB counterfactuals do not coincide")
            rows[(r["method"],name,r["product"])].append(r)
    out = {}
    for method in ("rgb","joint","shift"):
        by_condition = {}
        for name in cells:
            scores = {}
            for (m,c,p),items in rows.items():
                if (m,c)!=(method,name):
                    continue
                labels = [r["gt"] for r in items]
                scores[p] = dict(auc=auc([r["margin"] for r in items],labels),
                                 accuracy=mean(r["correct"] for r in items),
                                 valid=mean(r["top1"] is not None for r in items),
                                 mean_margin=mean(r["margin"] for r in items))
            macro = {k:mean(x[k] for x in scores.values()) for k in next(iter(scores.values()))}
            by_condition[name] = dict(macro=macro,products=scores)
        products = sorted(by_condition["E0V0"]["products"])
        def effect(a,b):
            return boot([by_condition[a]["products"][p]["auc"]-by_condition[b]["products"][p]["auc"]
                         for p in products])
        out[method] = dict(cells=by_condition,effects={
            "add_expert_given_V0":effect("E1V0","E0V0"),"add_expert_given_V1":effect("E1V1","E0V1"),
            "add_language_given_E0":effect("E0V1","E0V0"),"add_language_given_E1":effect("E1V1","E1V0")})
    return {"n":len(ids),"products":len(products),"methods":out}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base","expert","language","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    cfg = [json.loads((folder/"config.json").read_text(encoding="utf-8")) for folder in (a.base,a.expert,a.language)]
    for field in ("model_config_sha256","index_sha256","query_order"):
        if any(r[field]!=cfg[0][field] for r in cfg[1:]):
            raise ValueError("Mismatched model or query set")
    expected = [("matched",[0,1],False,False),("one",[0],True,False),("zero",[1],False,True)]
    for cfg_row,settings in zip(cfg,expected):
        v = cfg_row["args"]
        if (v["evidence"],v["shots"],v["gate_only_support"],v["no_visual_support"])!=settings:
            raise ValueError("Choose matched, expert-only and language-only trials, in this order")
        if any(v[k]!=cfg[0]["args"][k] for k in ("gate","maps","pixels","reuse","images")):
            raise ValueError("Model or expert changed")
    results = compare(*(completed(f) for f in (a.base,a.expert,a.language)))
    with a.output.open("x",encoding="utf-8") as handle:
        json.dump(results,handle,indent=2,allow_nan=False)
    print(results["n"],"matched images")
    for m,t in results["methods"].items():
        print(m,{k:round(r["macro"]["auc"],4) for k,r in t["cells"].items()})
