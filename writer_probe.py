"""Test whether localized channel edits carry defect identity after Qwen's merger.

Use audited FP32 query caches from two disjoint cohorts. Encode both banks
without class annotations before reading masks. Only the scorer uses labels.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from defect_types import Merger,centered_pool,digest,encode,evaluate
from evaluate_budget import raster
from fresh_index import write_json
from task_alignment import TrustGate,compare,descriptor,standardize
from writer_eval import load


BASE = ("joint","linear","vision","pooled")
NULLS = ("neutral","shift","no_diff","channel_shift","appearance_shift","opposite")
RESIDUALS = ("joint","shift","appearance_shift")


def names(heads):
    return ["uniform","position","fixed",*heads,*NULLS,*("change_"+n for n in RESIDUALS)]


def vectors(heads,record,merge,x,z,grid,score,reference,budget):
    """Read every treatment using the SAME unmodified expert location weights."""
    h = descriptor(score,grid,16,2)
    d = compare(x,reference)
    parts = x,h,d,int(reference is not None)
    prior = TrustGate.prior(h)
    fixed = centered_pool(prior)
    base = standardize(z)
    result = {"uniform":base.mean(0),"position":raster(prior,grid).reshape(-1),"fixed":fixed@base}
    def project(delta):
        if (delta.norm(dim=1)>budget*x.norm(dim=1)+1e-5).any():
            raise ValueError("Unexpected norm violation")
        return fixed@standardize(merge(x+delta))
    def note(key,value):
        record[("one" if reference is not None else "zero")+"."+key].append(float(value))
    joint = None
    for name in [*heads,*NULLS]:
        head = heads.get(name,heads["joint"])
        intervention = "aligned" if name in heads else name
        delta,_ = head.change(parts,grid,intervention)
        result[name] = project(delta)
        note(name+".pre",delta.norm()/x.norm().clamp_min(1e-9))
        note(name+".post",(result[name]-result["fixed"]).norm()/result["fixed"].norm().clamp_min(1e-9))
        if name=="joint":
            joint = delta
        if name=="appearance_shift":
            torch.testing.assert_close(joint.norm(dim=1),delta.norm(dim=1),atol=2e-6,rtol=1e-5)
            note(name+".cosine",F.cosine_similarity(joint.flatten(),delta.flatten(),dim=0))
    # The heat effect is relative to neutral heat with the same appearance
    # intervention. The aligned heat still sets the common location weights.
    neutral = h.clone()
    neutral[:,:-1] = .5
    alt,_ = heads["joint"].change((x,neutral,d,parts[-1]),grid,"appearance_shift")
    control = project(alt)
    for name in RESIDUALS:
        ref = control if name=="appearance_shift" else result["neutral"]
        result["change_"+name] = result[name]-ref
    note("heat_fraction",(result["change_joint"].norm()/
                         (result["joint"]-result["fixed"]).norm().clamp_min(1e-9)))
    return result


def main(args):
    torch.set_num_threads(args.threads)
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    heads,settings,files = {},None,{}
    for name in (BASE if args.without_six else (*BASE,"six")):
        head,cfg = load(args.writers,name,"cpu")
        sig = {k:cfg[k] for k in ("model_config","pixels","calibration","expert","budget","epochs",
                                  "seed","train_images","binary_only","patch","group","width","rank")}
        if settings is not None and sig!=settings:
            raise ValueError("Mismatched training protocols")
        heads[name],settings = head,sig
        files[name] = digest(args.writers/name/"adapter.safetensors")
    if digest(args.model/"config.json")!=settings["model_config"] or settings["patch"]!=16 or settings["group"]!=2:
        raise ValueError("Unexpected Qwen checkpoint or visual grid")
    settings["levels"] = settings["calibration"]
    merge = Merger(args.model)
    out.mkdir(parents=True,exist_ok=False)
    methods = names(heads)
    draws = {}
    for part,index,cache,maps in zip(("gallery","queries"),args.index,args.baseline,args.maps):
        record = defaultdict(list)
        encode(index,cache,maps,heads,record,settings,merge,out/part,reader=vectors)
        draws[part] = {k:dict(mean=mean(v),max=max(v),n=len(v)) for k,v in record.items()}
    pairs = [("joint",m) for m in [*heads,*NULLS] if m!="joint"]
    pairs += [("change_joint","change_"+name) for name in RESIDUALS if name!="joint"]
    write_json(out/"settings.json",dict(configuration=settings,adapter_sha256=files,methods=methods,pairs=pairs))
    write_json(out/"magnitudes.json",draws)
    report = evaluate(args.index,args.images,out,methods_list=methods,extra_pairs=pairs)
    write_json(out/"report.json",report)
    for purity,summary in report["thresholds"].items():
        print(purity,summary["counts"],summary["paired"].get("one.joint-appearance_shift"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","images","writers","output"):
        p.add_argument("--"+k,required=True,type=Path)
    for k in ("index","baseline","maps"):
        p.add_argument("--"+k,required=True,type=Path,nargs=2,metavar=("GALLERY","QUERIES"))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--without-six",action="store_true")
    main(p.parse_args())
