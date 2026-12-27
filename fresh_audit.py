"""Audit fresh maps, raw photos, correspondence and QA separation. Publish
shot-specific model manifests only after every expected file has passed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from build_visa import digest
from fresh_index import load_index, local_path, validate_mask, write_json
from fresh_scores import SHOTS, GRID, map_name
from package_pilot import write, records
from visa_experts import calibrate


def check_map(path,side,mode,levels):
    with np.load(path,allow_pickle=False) as data:
        if sorted(data.files)!=["neighbors","raw","score"]:
            raise ValueError("Unexpected heatmap keys")
        raw,score,indices = (data[k] for k in ["raw","score","neighbors"])
    for a,hi in [(raw,2),(score,1)]:
        if a.shape!=(side,side) or a.dtype!=np.float32 or not np.isfinite(a).all() or a.min()<0 or a.max()>hi:
            raise ValueError("Invalid continuous map")
    expected = calibrate(torch.from_numpy(raw),torch.tensor(levels)).numpy()
    if not np.allclose(expected,score,rtol=1e-6,atol=1e-7):
        raise ValueError("Calibration mismatch")
    if indices.shape!=(side,side,3) or indices.dtype!=np.int16 or indices.min()<0 or indices.max()>=side**2:
        raise ValueError("Invalid match index")
    if not np.all(np.diff(np.sort(indices,axis=-1),axis=-1)>0):
        raise ValueError("Matches must be distinct")
    if mode=="zero":
        y,x = np.indices((side,side))
        if (np.maximum(abs(indices//side-y[...,None]),abs(indices%side-x[...,None]))<=2).any():
            raise ValueError("0-shot self-neighborhood leakage")
    return float(raw.min()),float(raw.max())


def expert_summary(root,name,index,rows,photos):
    path = root/"heatmaps"/name
    info = json.loads((path/"complete.json").read_text(encoding="utf8"))
    if (info["photo_index_sha256"]!=index or info["encoder"]!=name or info["grid"]!=GRID[name]
            or info["queries"]!=len(rows) or info["maps"]!=2*len(rows) or info["shots"]!=list(SHOTS)):
        raise ValueError("Wrong expert metadata")
    if info["dataset_photos"]!=photos:
        raise ValueError("Expert did not see exactly the registered photos")
    if digest(path/"sha256.json")!=info["sha256_manifest"]:
        raise ValueError("Changed map digests")
    hashes = json.loads((path/"sha256.json").read_text(encoding="utf8"))
    if len(hashes)!=len(rows)*2:
        raise ValueError("Unexpected map count")
    nonconstant = Counter()
    for shot in SHOTS:
        for row in rows:
            key = map_name(name,shot,row["id"])
            p = local_path(root,key)
            if digest(p)!=hashes[key]:
                raise ValueError("Map changed "+key)
            lo,hi = check_map(p,info["grid"],shot,info["quantiles"][shot])
            nonconstant[shot] += int(hi>lo)
    if min(nonconstant.values())==0:
        raise ValueError("Only constant fields")
    return dict(nonconstant=dict(nonconstant),map_count=len(hashes),grid=info["grid"],
                weights=info["weights"],source_quantiles=info["quantiles"],
                first_utc=info["started"],last_utc=info["finished"],complete_sha256=digest(path/"complete.json"))


def model_view(rows,experts,shot):
    if shot not in SHOTS:
        raise ValueError("Unknown shot")
    for r in rows:
        obj = {k:r[k] for k in ("id","product","image","size_wh")}
        if shot=="one":
            obj["reference"] = r["reference"]
        obj["maps"] = {name:map_name(name,shot,r["id"]) for name in experts}
        yield obj


def verify(root,experts):
    if not experts or len(set(experts))!=len(experts) or set(experts)-set(GRID):
        raise ValueError("Invalid expert list")
    rows,index = load_index(root)
    files = json.loads((root/"provenance"/"files.json").read_text(encoding="utf8"))
    for name,h in files.items():
        if digest(local_path(root,name))!=h:
            raise ValueError("Changed input "+name)
    photos = {n:h for n,h in files.items() if n.startswith("rgb/")}
    targets = records(root/"evaluation"/"labels.jsonl")
    labels = {t["id"]:t for t in targets}
    refs = json.loads((root/"evaluation"/"supports.json").read_text(encoding="utf8"))
    per_product,cohorts = Counter(),Counter()
    if len(labels)!=len(rows) or len(labels)!=len(targets) or len(photos)!=len(rows)+len(refs):
        raise ValueError("Photo/label mismatch")
    for r in rows:
        t = labels[r["id"]]
        ref = refs[r["product"]]
        if (ref["path"]!=r["reference"] or ref["original"]!=t["original_reference"]
                or not ref["upstream_id"].startswith("VisA/"+r["product"]+"/train/good/")):
            raise ValueError("Wrong reference")
        if t["gt"]!=int(bool(t["mask"])) or t["gt"]!=int(t["foreground_pixels"]>0):
            raise ValueError("Mask and label mismatch")
        if t["mask"] and validate_mask(local_path(root,t["mask"]),tuple(r["size_wh"]))!=t["foreground_pixels"]:
            raise ValueError("Mask size or area mismatch")
        per_product[r["product"]]+=1
        cohorts[t["cohort"]]+=1
    questions = records(root/"questions.jsonl")
    answer_rows = records(root/"evaluation"/"answers.jsonl")
    answers = {a["qid"]:a for a in answer_rows}
    if len(questions)!=len(answers) or len(answers)!=len(answer_rows) or {q["qid"] for q in questions}!=set(answers):
        raise ValueError("Mismatched QA IDs")
    count = Counter()
    for q in questions:
        a = answers[q["qid"]]
        if (labels[q["id"]]["excluded_qa"] or a["answer"] not in q["options"] or
                q["qid"]!=q["id"]+"_"+str(a["original_index"]) or set(q)!={"id","qid","question","options"}):
            raise ValueError("Unexpected QA data")
        if a["type"]=="Anomaly Detection":
            count[q["id"]]+=1
            answer_text = q["options"][a["answer"]].strip().lower().rstrip(".")
            if {"yes":1,"no":0}.get(answer_text)!=labels[q["id"]]["gt"]:
                raise ValueError("QA detection mismatch")
    if count!=Counter({r["id"]:1 for r in targets if not r["excluded_qa"]}):
        raise ValueError("Wrong detection QA count")
    result = dict(queries=len(rows),references=len(refs),masks=sum(t["gt"] for t in targets),
                  eligible_qa_images=len(count),qa_pairs=len(answers),products=dict(per_product),
                  cohorts=dict(cohorts),experts={},photo_index_sha256=index,heatmaps=0)
    for expert in experts:
        summary = expert_summary(root,expert,index,rows,photos)
        result["experts"][expert] = summary
        result["heatmaps"]+=summary["map_count"]
        print("Verified",expert,summary["map_count"],"new maps",flush=True)
    return result,rows


def publish(root,experts,check_only=False):
    torch.set_num_threads(1)
    report,rows = verify(root,experts)
    report["model_manifests"] = {}
    for shot,filename in zip(SHOTS,("inputs_0shot.jsonl","inputs_1shot.jsonl")):
        dest = root/filename
        view = list(model_view(rows,experts,shot))
        if not check_only:
            write(dest,view)
        if records(dest)!=view:
            raise ValueError("Unexpected model inputs")
        report["model_manifests"][filename] = digest(dest)
    if check_only:
        if json.loads((root/"checks.json").read_text(encoding="utf8"))!=report:
            raise ValueError("Audit report mismatch")
    else:
        write_json(root/"checks.json",report)
    print({k:report[k] for k in ("queries","references","masks","eligible_qa_images","qa_pairs","heatmaps")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--experts",nargs="+",choices=list(GRID),required=True)
    p.add_argument("--check-only",action="store_true")
    a = p.parse_args()
    publish(a.root,a.experts,a.check_only)
