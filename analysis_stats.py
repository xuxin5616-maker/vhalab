"""Paired descriptive estimates across held-out products, plus frozen score fusion."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors import safe_open


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(map(json.loads,f))


def boot(delta, seed=91, n=20000):
    a = np.asarray(delta,dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("No finite paired outcomes")
    rng = np.random.default_rng(seed)
    samples = a[rng.integers(len(a),size=(n,len(a)))].mean(1)
    return dict(products=len(a),mean=float(a.mean()),low=float(np.quantile(samples,.025)),
                high=float(np.quantile(samples,.975)),better=int((a>0).sum()),tied=int((a==0).sum()))


def auc(score, y):
    s = np.asarray(score,dtype=np.float64)
    yy = np.asarray(y,dtype=bool)
    if not (np.isfinite(s).all() and yy.any() and (~yy).any()):
        raise ValueError("Expected finite scores with both labels")
    d = s[yy][:,None]-s[~yy][None,:]
    return float(np.mean((d>0)+.5*(d==0)))


def expert_metrics(expert):
    report = json.loads((expert/"summary.json").read_text(encoding="utf-8"))
    by_key = {(r["product"],r["mode"]):r for r in report["metrics"]}
    products = sorted(set(p for p,_ in by_key))
    gains = {}
    for k in ("image_auc","patch_ap"):
        for mode in ("one","group"):
            shared = [p for p in products if all(by_key[p,t][k] is not None for t in (mode,"zero"))]
            gains[mode+"_minus_zero_"+k] = boot([by_key[p,mode][k]-by_key[p,"zero"][k] for p in shared])
    return {"encoder":report["encoder"],"macro":report["macro"],"paired":gains}


def image_evidence(index, expert, id_mode):
    if id_mode not in ("zero","one","group"):
        raise ValueError("Unknown evidence protocol")
    products = defaultdict(list)
    for r in rows(index):
        products[r["product"]].append(r["id"])
    outcome = {}
    for product, ids in products.items():
        with safe_open(str(expert/(product+".safetensors")),framework="numpy") as f:
            digest = sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
            if f.metadata()["rows"]!=digest:
                raise ValueError("Order mismatch")
            raw = f.get_tensor("raw_"+id_mode).reshape(len(ids),-1)
            s = f.get_tensor(id_mode).reshape(len(ids),-1)
        k = (s.shape[1]+99)//100
        original = np.sort(raw,axis=1)[:,-k:].mean(1)
        p = np.sort(s,axis=1)[:,-k:].astype(np.float64).mean(1).clip(1e-5,1-1e-5)
        logits = np.log(p)-np.log1p(-p)
        for key,v,logit in zip(ids,original,logits):
            outcome[key] = (float(v),float(logit))
    return outcome


def completed(path):
    expected = json.loads((path/"complete.json").read_text(encoding="utf-8"))
    data = rows(path/"predictions.jsonl")
    if len(data)!=expected["records"]:
        raise ValueError("Predictions not complete")
    return data


def late_metrics(index,baseline,expert):
    records = completed(baseline)
    products = sorted({v["product"] for v in records})
    lookup = {mode:image_evidence(index,expert,mode) for mode in ("zero","one","group")}
    out = []
    for shots in (0,1):
        for mode,evidence in lookup.items():
            stats = {}
            for product in products:
                q = [v for v in records if v["method"]=="rgb" and v["task"]=="v0" and
                     v["shots"]==shots and v["product"]==product]
                if not q:
                    continue
                labels = np.array([r["gt"] for r in q])
                rgb = np.array([r["margin"] for r in q])
                raw,logit = np.array([evidence[r["id"]] for r in q]).T
                pair = rgb+logit
                stats[product] = dict(rgb_auc=auc(rgb,labels), expert_auc=auc(raw,labels),
                                      transformed_expert_auc=auc(logit,labels), late_auc=auc(pair,labels),
                                      late_accuracy=float(np.mean((pair>0)==labels)))
            if stats:
                avg = {k:mean(d[k] for d in stats.values()) for k in next(iter(stats.values()))}
                out.append(dict(shots=shots,expert=mode,macro=avg,products=stats,
                                late_minus_expert=boot([v["late_auc"]-v["expert_auc"] for v in stats.values()])))
    return out


def comparisons(run):
    metrics = json.loads((run/"metrics.json").read_text(encoding="utf-8"))
    by_key = {(r["task"],r["shots"],r["method"]):r for r in metrics}
    report = []
    for (task,shots,method),entry in sorted(by_key.items()):
        others = []
        if shots==1 and (task,0,method) in by_key:
            others.append((task,0,method))
        if method=="joint":
            others.extend((task,shots,k) for k in ("rgb","shift","raw","visual","global","random")
                          if (task,shots,k) in by_key)
        for other in others:
            test = by_key[other]
            if entry["products"].keys()!=test["products"].keys():
                raise ValueError("Unpaired product sets")
            pairs = [(entry["products"][p],test["products"][p]) for p in sorted(entry["products"])]
            for key in ("auc","choice_accuracy","first_accuracy","positive_minus_negative_margin"):
                if key not in entry["macro"] or key not in test["macro"]:
                    continue
                delta = boot([x[key]-y[key] for x,y in pairs])
                report.append(dict(task=task,metric=key,shots=shots,method=method,
                                   baseline=other[2],baseline_shots=other[1],**delta))
    return report


def diagnostic(index,expert,run,areas):
    """Post-hoc strata only. Uses GT to describe errors, never to modify predictions."""
    results = completed(run)
    area = {r["id"]:r["foreground"] for r in areas["queries"]}
    cut = areas["summary"]["foreground_quantiles"]["median"]
    out = {}
    for shots,mode in enumerate(("zero","one")):
        evidence = image_evidence(index,expert,mode)
        source = {r["id"]:r for r in results if r["task"]=="v0" and r["method"]=="rgb" and r["shots"]==shots}
        target = {r["id"]:r for r in results if r["task"]=="v0" and r["method"]=="joint" and r["shots"]==shots}
        if not target:
            continue
        if source.keys()!=target.keys():
            raise ValueError("Unpaired examples")
        bins = defaultdict(list)
        for key,row in source.items():
            bins["normal" if not row["gt"] else "small" if area[key]<=cut else "large"].append(key)
        for p in sorted({r["product"] for r in source.values()}):
            for y,group in ((0,"high_normal"),(1,"low_defective")):
                eligible = [k for k,r in source.items() if r["gt"]==y and r["product"]==p]
                order = sorted(eligible,key=lambda k:evidence[k][0],reverse=y==0)
                bins[group].extend(order[:max(1,len(order)//4)])
        for group,keys in bins.items():
            pairs = [(source[k],target[k]) for k in keys]
            stats = dict(n=len(pairs),before=mean(a["correct"] for a,b in pairs),
                         after=mean(b["correct"] for a,b in pairs),
                         shift_to_yes=mean(b["margin"]-a["margin"] for a,b in pairs),
                         corrected=sum(b["correct"] and not a["correct"] for a,b in pairs),
                         harmed=sum(a["correct"] and not b["correct"] for a,b in pairs))
            out[str(shots)+"_"+group] = stats
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experts",nargs="+",type=Path,required=True)
    p.add_argument("--index",type=Path,required=True,help="Directory containing pilot.jsonl and pilot_hashes.json")
    p.add_argument("--baseline",type=Path)
    p.add_argument("--fusion",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    pilot = a.index/"pilot.jsonl"
    record = dict(experts={d.name:expert_metrics(d) for d in a.experts})
    if a.baseline:
        record.update(baseline=comparisons(a.baseline),
                      late={d.name:late_metrics(pilot,a.baseline,d) for d in a.experts})
    if a.fusion:
        areas = json.loads((a.index/"pilot_hashes.json").read_text(encoding="utf-8"))
        info = json.loads((a.fusion/"config.json").read_text(encoding="utf-8"))
        use = [d for d in a.experts if d.name==Path(info["args"]["maps"]).name]
        if len(use)!=1 or info["args"]["evidence"]!="matched":
            raise ValueError("Matched evidence and a unique expert directory required for subgroup reporting")
        record.update(fusion=comparisons(a.fusion),subgroups=diagnostic(pilot,use[0],a.fusion,areas))
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(record,f,indent=2,allow_nan=False)
    print("Saved",a.output)
