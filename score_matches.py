"""Offline localization and within-product category scoring for match_alignment.

This file receives only completed feature banks and separate evaluation labels.
Pilot anomalies form a gallery for a retrieval diagnostic, never for inference.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from analysis_stats import boot
from build_visa import digest
from budget_control import centered,reassign
from defect_types import dominant_type,match_rows,compare_types
from evaluate_budget import measure
from fresh_index import load_index,local_path,write_json
from fresh_scores import SHOTS
from match_alignment import parse,token_order
from package_pilot import records


def read_tensors(path,ids,index):
    with safe_open(str(path),framework="pt") as src:
        meta = src.metadata()
        if json.loads(meta["ids"])!=ids or meta["index"]!=index:
            raise ValueError("Image order, ID or version mismatch")
        data = {k:src.get_tensor(k) for k in src.keys()}
    if any(len(t)!=len(ids) or not torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Invalid tensor bank")
    return data


def pairs(rows,names):
    return {a+"-"+b:boot([r[a]-r[b] for r in rows]) for a,b in names
            if rows and all(a in r and b in r for r in rows)}


def type_summary(products,blocks=(9,18,27)):
    names = [(f"{k}.residual",f"{k}.{b}") for b in ("fixed","wrong","coordinate","uniform")
             for k in blocks]
    names += [("away",b) for b in ("merged","toward","misplaced")]
    names += [(f"{blocks[-1]}.attend",f"{blocks[-1]}.{b}") for b in ("residual","decoy","fixed","wrong")]
    totals = {k:sum(r["counts"][k] for r in products.values())
              for k in ("gallery","queries","usable","comparisons")}
    result = {"counts":totals,"per_product":products}
    for mode in SHOTS:
        rows = [r[mode] for r in products.values() if r["counts"]["usable"]]
        if rows:
            result[mode] = dict(products=len(rows),macro={n:mean(r[n] for r in rows) for n in rows[0]},
                                paired=pairs(rows,names))
    return result


def localization_summary(products):
    result = {"per_product":products}
    for mode in SHOTS:
        selected = [r[mode] for r in products.values() if r.get(mode)]
        result[mode] = {}
        if not selected:
            continue
        for method in selected[0]:
            rows = [v[method] for v in selected]
            result[mode][method] = {k:(mean if k in ("ap","auc") else sum)(v[k] for v in rows)
                                   for k in rows[0]}
        result[mode]["products"] = len(selected)
        result[mode]["paired_ap"] = pairs([{k:s["ap"] for k,s in v.items()} for v in selected],
                                            [("rank","prior"),("rank","rank_shift"),("attend","rank"),
                                             ("attend","prior"),("attend","decoy")])
    return result


def score_types(bank,labels,a,b,purity):
    ids,matches,counts = match_rows([labels[j] for j in a],[labels[j] for j in b],purity)
    report = dict(counts=counts)
    if matches:
        for mode in SHOTS:
            report[mode] = {}
            for name,tensor in bank.items():
                key = mode+".reps."
                if name.startswith(key):
                    vals = compare_types(tensor[a],tensor[b],ids,matches)
                    report[mode][name[len(key):]] = mean(vals)
    return report


def guidance(columns,bank,selection,mode,order=None):
    """Rerank using the original formula and verify it reproduces earlier scores."""
    if mode+".local.attend" not in bank:
        return
    slots = 1 if order is None else 4
    for cue in ("aligned","attend","decoy"):
        data = []
        for row,(ix,prior) in enumerate(zip(selection,columns["prior"])):
            d = bank[mode+".local."+cue][ix]
            if order is not None:
                d = d[order]
            valid = torch.ones_like(d,dtype=torch.bool)
            z = centered(d,valid,slots)
            correction = .5*(z/(2*z.abs().median().clamp_min(1e-6))).tanh()
            new = reassign(prior,prior+correction,valid,slots)
            if cue=="aligned" and not torch.equal(columns["rank"][row],new):
                raise ValueError("Reference reranking failed to reproduce the original")
            if not torch.equal(new.reshape(-1,slots).sort(0).values,prior.reshape(-1,slots).sort(0).values):
                raise AssertionError("Failed to conserve individual scores")
            data.append(new)
        if cue!="aligned":
            columns[cue] = data


def mixture(bank,selection):
    if "zero.local.attend" not in bank:
        return {}
    results = {}
    for mode in SHOTS:
        prior = bank[mode+".maps.prior"][selection]
        fields = {}
        for name in ("candidates","load_fixed","load_attend","load_decoy"):
            vals = bank[mode+".local."+name][selection].double()
            hot = vals[prior>0]
            fields[name] = dict(full=float(vals.mean()),positive=float(hot.mean()) if hot.numel() else None)
        results[mode] = dict(positive=int((prior>0).sum()),total=prior.numel(),mean=fields)
    return results


def mix_summary(groups):
    usable = {p:r for p,r in groups.items() if r}
    if not usable:
        return {}
    report = {"products":usable}
    for mode in SHOTS:
        rows = [r[mode] for r in usable.values()]
        fields = {}
        for name in rows[0]["mean"]:
            fields[name] = {}
            for subset in ("full","positive"):
                data = [r["mean"][name][subset] for r in rows if r["mean"][name][subset] is not None]
                fields[name][subset] = dict(products=len(data),mean=mean(data) if data else None)
        report[mode] = dict(total=sum(r["total"] for r in rows),
                            positive=sum(r["positive"] for r in rows),macro=fields)
    return report


def score_maps(bank,coverage,labels,selection):
    truth = coverage[selection].flatten(1)[:,token_order()]
    if not truth.ge(.01).any():
        return {"skipped":len(selection)}
    result = {}
    for mode in SHOTS:
        columns = {}
        prefix = mode+".maps."
        for name,t in bank.items():
            if name.startswith(prefix):
                columns[name[len(prefix):]] = list(t[selection][:,token_order()].unbind(0))
        if set(columns)!={"prior","rank","rank_shift"}:
            raise ValueError("Wrong map controls")
        # safetensors stores keys in implementation-defined order.
        columns = {k:columns[k] for k in ("prior","rank","rank_shift")}
        guidance(columns,bank,selection,mode,token_order())
        result[mode] = measure(columns,list(truth.unbind(0)),labels[selection].tolist())
    return result


def analyze(root,features,truth_dir,output):
    torch.set_num_threads(2)
    rows,index = load_index(root)
    status = parse(features/"complete.json")
    if (status["smoke"] or status["queries"]!=len(rows) or status["photo_index_sha256"]!=index
            or digest(root/"heatmaps"/status["encoder"]/"sha256.json")!=status["source"]):
        raise ValueError("Incomplete run or mismatched dataset")
    groups = defaultdict(list)
    for r in rows:
        groups[r["product"]].append(r["id"])
    if set(status["outputs"])!={p+".safetensors" for p in groups}:
        raise ValueError("Missing product")
    for name,h in status["outputs"].items():
        if digest(local_path(features,name))!=h:
            raise ValueError("Feature bank changed")
    labels = {r["id"]:r for r in records(root/"evaluation"/"labels.jsonl")}
    if len(labels)!=len(rows):
        raise ValueError("Non-unique or missing evaluation IDs")
    report = {"inputs":status,"truth_source":digest(root/"evaluation"/"labels.jsonl"),
              "gallery":"pilot","query":"remaining","code":digest(Path(__file__))}
    types = {"0.9":{},"1.0":{}}
    localization,loads = {},{}
    for product,ids in sorted(groups.items()):
        selected = [labels[key] for key in ids]
        a = [j for j,r in enumerate(selected) if r["cohort"]=="pilot"]
        b = [j for j,r in enumerate(selected) if r["cohort"]=="remaining"]
        if len(a)!=16 or len(a)+len(b)+16!=len(ids) or set(a)&set(b):
            raise ValueError("Expected two disjoint prior cohorts plus remaining queries")
        name = product+".safetensors"
        bank = read_tensors(features/name,ids,index)
        truth = read_tensors(truth_dir/name,ids,index)
        y = torch.tensor([r["gt"] for r in selected],dtype=torch.bool)
        if not torch.equal(truth["labels"],y) or not torch.equal(truth["coverage"].flatten(1).amax(1)>0,y):
            raise ValueError("Label mismatch")
        localization[product] = score_maps(bank,truth["coverage"],y,b)
        loads[product] = mixture(bank,b)
        labels_here = []
        for row in selected:
            if not row["mask"] or row["cohort"]=="replication":
                labels_here.append(None)
            else:
                with Image.open(local_path(root,row["mask"])) as im:
                    labels_here.append(dominant_type(product,np.asarray(im)))
        for k,values in types.items():
            values[product] = score_types(bank,labels_here,a,b,float(k))
        print(product,len(b),types["0.9"][product]["counts"],flush=True)
    report["localization"] = localization_summary(localization)
    report["mixing"] = mix_summary(loads)
    report["retrieval"] = {key:type_summary(values) for key,values in types.items()}
    write_json(output,report)
    for mode in SHOTS:
        print(mode,"localization",report["localization"][mode].get("paired_ap"))
        print(mode,"retrieval",report["retrieval"]["0.9"].get(mode,{}).get("macro"))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root","features","truth","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    analyze(args.root,args.features,args.truth,args.output)
