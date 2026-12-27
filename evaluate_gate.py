"""Diagnose reliability independently of the decoder, on unseen target products.

GT is loaded only for scoring and constructing held-out evaluation pairs. Paired
tests use one image, same merger slot, and the exact same score patch at both
sites. They do not modify any model parameters or main-test predictions.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from safetensors import safe_open
import torch

from analysis_stats import boot
from fusion_eval import load_gate, maps_for
from qwen_language import read_rgb
from qwen_source import coverage
from semantic_pilot import discrimination
from task_alignment import compare, descriptor, shift_groups
from visa_experts import fingerprint,load_pilot


def tokens(path):
    with safe_open(str(path),framework="pt") as f:
        return f.get_tensor("x").float(),tuple(json.loads(f.metadata()["grid"]))


def within_image_pairs(gate,x,diff,desc,gt,slots=4):
    """Compare true and clean patches after fixing map content by intervention."""
    pos,neg,high,low = [],[],[],[]
    score = desc[:,:-1].mean(1)
    for slot in range(slots):
        yes = torch.where(gt[slot::slots]>=.01)[0]*slots+slot
        no = torch.where(gt[slot::slots]<1e-6)[0]*slots+slot
        if len(yes)==0 or len(no)==0:
            continue
        # Hard controls: nearest original teacher score on this image and slot.
        closest = no[(score[yes,None]-score[no][None,:]).abs().argmin(1)]
        pos.append(yes)
        neg.append(closest)
        ids = torch.arange(slot,len(x),slots)
        high.append(ids[score[ids].argmax()].repeat(len(yes)))
        low.append(ids[score[ids].argmin()].repeat(len(yes)))
    if not pos:
        return None
    p,n,h,l = map(torch.cat,(pos,neg,high,low))
    lengths = len(p)
    indices = torch.cat([p,n]*3)
    neutral = torch.full_like(desc[p],.5)
    neutral[:,-1] = 1.
    maps = torch.cat([desc[h],desc[h],desc[l],desc[l],neutral,neutral])
    y = gate(x[indices],maps,diff[indices])[0].reshape(6,lengths)
    ph,nh,pl,nl,p0,n0 = y

    def win(a,b):
        return ((a>b).float()+.5*(a==b).float()).mean().item()
    return {"high_win":win(ph,nh),"low_win":win(pl,nl),"neutral_win":win(p0,n0),
            "interaction":float(((ph-pl)-(nh-nl)).mean()),"pairs":lengths,
            "distinct_clean":int(n.unique().numel()),"teacher_gap":float((score[p]-score[n]).abs().mean())}


def image_tail(x):
    return x.topk((len(x)+99)//100).values.mean()


def per_product(scores,truth,image_labels,interventions):
    gt = torch.cat(truth)
    keep = (gt>=.01)|(gt<1e-6)
    y = gt>=.01
    out = {"positive_cells":int(y.sum()), "valid_cells":int(keep.sum())}
    for name,values in scores.items():
        field = torch.cat(values)
        image = torch.stack([image_tail(v) for v in values])
        out[name+"_image_auc"] = discrimination(image,torch.tensor(image_labels))["auc"]
        out[name+"_patch_ap"] = discrimination(field[keep],y[keep])["ap"]
    before = torch.cat(scores["prior"])>0
    after = torch.cat(scores["joint"])>0
    out["counts"] = {k:int((v&keep).sum()) for k,v in {
        "fp_before":before&~y,"fp_after":after&~y,"suppressed":before&~after&~y,
        "added_fp":~before&after&~y,"miss_before":~before&y,"miss_after":~after&y,
        "rescued":~before&after&y,"lost":before&~after&y}.items()}
    checks = [i for i in interventions if i]
    out["interventions"] = {"images":len(checks),"pairs":sum(r["pairs"] for r in checks),
                            "distinct_clean":sum(r["distinct_clean"] for r in checks)}
    if checks:
        for key in ("high_win","low_win","neutral_win","interaction","teacher_gap"):
            out["interventions"][key]=mean(v[key] for v in checks)
    return out


def summarize(entries):
    out = {}
    for mode in ("zero","one"):
        rows = [r["stats"] for r in entries if r["mode"]==mode]
        fields = [k for k in rows[0] if k.endswith(("_ap","_auc"))]
        macro = {k:mean(r[k] for r in rows) for k in fields}
        macro["joint_minus_prior_ap"]=boot([r["joint_patch_ap"]-r["prior_patch_ap"] for r in rows])
        macro["pooled_counts"] = {k:sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
        subset = [r["interventions"] for r in rows if r["interventions"]["images"]]
        macro["intervention_products"] = len(subset)
        macro["interventions"] = {k:(sum if k in ("pairs","images","distinct_clean") else mean)(r[k] for r in subset)
                                  for k in subset[0]} if subset else {}
        out[mode]=macro
    return out


@torch.no_grad()
def evaluate(a):
    torch.set_num_threads(a.threads)
    gate,_,cfg = load_gate(a.gate,"cpu")
    manifest = json.loads((a.baseline/"config.json").read_text(encoding="utf-8"))
    if manifest["model_config_sha256"]!=cfg["model_config"] or manifest["args"]["pixels"]!=cfg["pixels"]:
        raise ValueError("Gate and RGB cache mismatch")
    root = a.baseline/"views"
    entries = defaultdict(list)
    for product, rows in sorted(load_pilot(a.index).items()):
        if fingerprint(rows)!=manifest["query_order"][product]:
            raise ValueError("Wrong test split")
        ref = tokens(root/(product+"_support.safetensors"))[0]
        rgb = [tokens(root/(product+"_"+str(i)+".safetensors")) for i in range(len(rows))]
        delta = [compare(v[0],ref) for v in rgb]
        truth = [coverage(read_rgb(a.images/r["image"]),a.images/r["mask"] if r["mask"] else None,rgb[i][1])
                 for i,r in enumerate(rows)]
        for folder in a.experts:
            for mode in ("zero","one"):
                arr,encoder = maps_for(folder,product,rows,mode)
                checks, scores = [],defaultdict(list)
                for i,(x,grid) in enumerate(rgb):
                    d = delta[i] if mode=="one" else torch.zeros_like(x)
                    h = descriptor(arr[i],grid)
                    prior = gate.prior(h)
                    joint = gate(x,h,d)[0]
                    scores["mean"].append(h[:,:-1].mean(-1))
                    scores["prior"].append(prior)
                    scores["joint"].append(joint)
                    scores["shift"].append(shift_groups(joint,grid,2))
                    if mode=="one":
                        scores["without_reference_difference"].append(gate(x,h,torch.zeros_like(x))[0])
                    checks.append(within_image_pairs(gate,x,d,h,truth[i]))
                details = per_product(scores,truth,[r["gt"] for r in rows],checks)
                entries[encoder].append(dict(product=product,mode=mode,stats=details))
        print("Assessed",product,flush=True)
    out = {enc:dict(source_expert=cfg["expert"],macro=summarize(items),rows=items)
           for enc,items in entries.items()}
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    for enc in out:
        for mode,v in out[enc]["macro"].items():
            print(enc,mode,"prior",round(v["prior_patch_ap"],4),"joint",round(v["joint_patch_ap"],4),
                  "high_win",round(v["interventions"].get("high_win",0),4))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("index","images","gate","baseline","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--experts",nargs="+",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    evaluate(p.parse_args())
