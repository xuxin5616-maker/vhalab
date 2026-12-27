"""Track when following an expert helps or hurts on the same frozen questions.

Stratification is retrospective and uses only predictions that existed before
editing. Evaluation labels are never inputs to a model or a fitted threshold.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from analysis_stats import auc,completed,image_evidence,rows
from build_visa import digest
from fresh_index import write_json
from paired_answers import table
from source_thresholds import midpoints


GROUPS = ("both_right","rgb_only","expert_only","both_wrong")


def group(gt,rgb,expert):
    return GROUPS[2*int(gt!=rgb)+int(gt!=expert)]


def analyze(ids,truth,base,teacher,pred,values,products):
    if not ids or not all(set(x)>=set(ids) for x in (truth,base,teacher,pred,values,products)):
        raise ValueError("Require complete outcomes for each item")
    bins = {}
    for key in GROUPS:
        keep = [i for i in ids if group(truth[i],base[i],teacher[i])==key]
        fp = sum(truth[i]==0 and pred[i]==1 for i in keep)
        fn = sum(truth[i]==1 and pred[i]==0 for i in keep)
        cases = sum(int(truth[i]) for i in keep)
        bins[key] = dict(n=len(keep),normal=len(keep)-cases,abnormal=cases,fp=fp,fn=fn,
                         correct=len(keep)-fp-fn,wrong=fp+fn)
    correct = sum(r["correct"] for r in bins.values())
    assert correct==sum(int(pred[i]==truth[i]) for i in ids)
    assert sum(r["n"] for r in bins.values())==len(ids)
    wins = bins["expert_only"]["correct"]+bins["both_wrong"]["correct"]
    losses = bins["rgb_only"]["wrong"]+bins["both_right"]["wrong"]
    assert wins-losses==correct-sum(int(base[i]==truth[i]) for i in ids)
    scores = {}
    for p in sorted(set(products[i] for i in ids)):
        keep = [i for i in ids if products[i]==p]
        scores[p] = auc([values[i] for i in keep],[truth[i] for i in keep])
    return dict(by_group=bins,accuracy=correct/len(ids),macro_auc=mean(scores.values()),
                fp=sum(r["fp"] for r in bins.values()),fn=sum(r["fn"] for r in bins.values()),
                corrected=wins,harmed=losses,
                sole_expert_rescues=bins["expert_only"]["correct"],
                sole_rgb_errors=bins["rgb_only"]["wrong"])


def summarize(index,maps,run,centers):
    records = completed(run)
    inputs = {r["id"]:r for r in rows(index)}
    data = table(records)
    config = json.loads((run/"config.json").read_text(encoding="utf8"))
    sha = digest(index)
    meta = json.loads((maps/"summary.json").read_text(encoding="utf8"))
    if sha!=config["index_sha256"] or meta.get("protocol_index")!=sha:
        raise ValueError("Expert or decoder is from another split")
    report = {}
    for shot,mode in enumerate(("zero","one")):
        if (shot,"rgb","v0") not in data:
            continue
        evidence = image_evidence(index,maps,mode)
        rgb = data[shot,"rgb","v0"]
        ids = sorted(rgb)
        for i in ids:
            if rgb[i]["product"]!=inputs[i]["product"] or rgb[i]["gt"]!=inputs[i]["gt"]:
                raise ValueError("Decoder labels or product differ")
        truth = {i:rgb[i]["gt"] for i in ids}
        products = {i:rgb[i]["product"] for i in ids}
        base = {i:int(rgb[i]["choice"]==rgb[i]["yes"]) for i in ids}
        tag = str(shot)+"_"
        adj = {i:float(evidence[i][1])-centers[tag+"expert"] for i in ids}
        teacher = {i:int(adj[i]>0) for i in ids}
        groups = Counter(group(truth[i],base[i],teacher[i]) for i in ids)
        split = dict(n=len(ids),counts={k:groups[k] for k in GROUPS},
                     either_right=1-groups["both_wrong"]/len(ids),methods={})
        def add(name,values,pred=None):
            if name in split["methods"] or not all(math.isfinite(values[i]) for i in ids):
                raise ValueError("Duplicate or malformed decision method")
            labels = {i:int(values[i]>0) for i in ids} if pred is None else pred
            split["methods"][name] = analyze(ids,truth,base,teacher,labels,values,products)
            split["methods"][name]["score_ties"] = sum(values[i]==0 for i in ids)
        for (s,method,t),part in data.items():
            if s==shot and t=="v0":
                add(method,{i:part[i]["margin"] for i in ids},
                    {i:int(part[i]["choice"]==part[i]["yes"]) for i in ids})
        add("expert",adj,teacher)
        add("rgb_centered",{i:rgb[i]["margin"]-centers[tag+"rgb"] for i in ids})
        add("late",{i:rgb[i]["margin"]+evidence[i][1] for i in ids})
        add("late_centered",{i:rgb[i]["margin"]+evidence[i][1]-centers[tag+"late"] for i in ids})
        report[mode] = split
    return dict(analysis=report,source_midpoints=centers,expert=meta["encoder"],index_sha256=sha,
                predictions_sha256=digest(run/"predictions.jsonl"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index","maps","source","training_maps","run","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    args = p.parse_args()
    from safetensors import safe_open
    info = json.loads((args.maps/"summary.json").read_text(encoding="utf8"))
    baseline = json.loads((args.run/"config.json").read_text(encoding="utf8"))
    source = json.loads((args.source/"manifest.json").read_text(encoding="utf8"))
    for prod,cfg in source.items():
        if (cfg["model_config"]!=baseline["model_config_sha256"]
                or int(cfg["pixels"])!=baseline["args"]["pixels"]
                or cfg.get("support_calibration")!="1"):
            raise ValueError("Source decision threshold requires the same decoder and resolution")
        with safe_open(str(args.training_maps/(prod+".safetensors")),framework="numpy") as f:
            origin = f.metadata()
        if origin["encoder"]!=info["encoder"] or json.loads(origin["calibration"])!=info["source_calibration"]:
            raise ValueError("Source and target must use one calibrated expert")
    result = summarize(args.index,args.maps,args.run,midpoints(args.source,args.training_maps))
    result["source_examples"] = sum(2*int(cfg["grad_per_label"]) for cfg in source.values())
    write_json(args.output,result)
    for shot,r in result["analysis"].items():
        print(shot,r["counts"],"fraction with at least one correct",round(r["either_right"],4))
