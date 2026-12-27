"""Exploratory centering using 32 MVTec source cases, no target threshold fitting."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from safetensors import safe_open

from analysis_stats import completed, image_evidence


def midpoints(source,maps):
    data = defaultdict(list)
    manifest = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    for product in manifest:
        with safe_open(str(maps/(product+".safetensors")),framework="numpy") as f:
            if f.metadata()["rows"]!=manifest[product]["rows"]:
                raise ValueError("Wrong teacher file")
            levels = {}
            for shots,mode in enumerate(("zero","one")):
                p = f.get_tensor(mode).reshape(40,-1).astype("float64")
                k = (p.shape[1]+99)//100
                import numpy as np
                top = np.sort(p,axis=1)[:,-k:].mean(1).clip(1e-5,1-1e-5)
                levels[shots] = np.log(top)-np.log1p(-top)
        for i in range(40):
            with safe_open(str(source/(product+"_"+str(i)+".safetensors")),framework="numpy") as f:
                if f.metadata()["role"]!="grad":
                    continue
                gt = int(f.get_tensor("label"))
                for shots,score in enumerate([float(f.get_tensor("margins")[0]),float(f.get_tensor("support_margin"))]):
                    m = float(levels[shots][i])
                    crossed = float(levels[1-shots][i])
                    for method,value in (("rgb",score),("expert",m),("late",score+m),
                                         ("crossed_late",score+crossed)):
                        data[(shots,method,gt)].append(value)
    centers = {}
    for shots in (0,1):
        for method in ("rgb","expert","late","crossed_late"):
            values = [data[shots,method,k] for k in (0,1)]
            if not values[0] or len(values[0])!=len(values[1]):
                raise ValueError("Unbalanced source set")
            centers[str(shots)+"_"+method]=mean(mean(v) for v in values)
    return centers


def metrics(pairs,threshold):
    def correct(item):
        s,y = item
        return .5 if s==threshold else float((s>threshold)==bool(y))
    return {"n":len(pairs),"accuracy":mean(map(correct,pairs)),
            "tpr":mean(correct(row) for row in pairs if row[1]),
            "tnr":mean(correct(row) for row in pairs if not row[1]),
            "yes_rate":mean(s>threshold for s,y in pairs),"threshold":threshold}


def evaluate(centers,index,expert,baseline):
    results = {}
    for shots,mode in enumerate(("zero","one")):
        maps = image_evidence(index,expert,mode)
        opposite = image_evidence(index,expert,"one" if shots==0 else "zero")
        values = defaultdict(list)
        for r in baseline:
            if r["task"]!="v0" or r["shots"]!=shots:
                continue
            score,target = r["margin"],r["gt"]
            if r["method"]=="rgb":
                m = maps[r["id"]][1]
                values["late"].append((score+m,target))
                values["crossed_late"].append((score+opposite[r["id"]][1],target))
                values["expert"].append((m,target))
            values[r["method"]].append((score,target))
        for name,items in sorted(values.items()):
            cal = name if name in ("expert","late","crossed_late") else "rgb"
            results[str(shots)+"_"+name] = metrics(items,centers[str(shots)+"_"+cal])
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source","maps","index","expert","results","output"):
        parser.add_argument("--"+k,required=True,type=Path)
    a = parser.parse_args()
    c = midpoints(a.source,a.maps)
    results = evaluate(c,a.index,a.expert,completed(a.results))
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(dict(centers=c,results=results),f,indent=2,allow_nan=False)
    print({k:round(r["accuracy"],5) for k,r in results.items()})
