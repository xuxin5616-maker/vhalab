"""Does modifying vision features make similar defects look more alike?

Build feature banks first. Do not read any target masks until both banks are
complete. Evaluation compares disjoint queries and galleries within one product.
This is a representation diagnostic, NOT a normal-only few-shot classifier.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from analysis_stats import auc, boot
from budget_control import contrast_step, corrected, neighbors
from evaluate_budget import raster
from fusion_eval import load_gate, maps_for
from task_alignment import amplitude, compare, descriptor, shift_groups, standardize, update
from visa_experts import fingerprint, load_pilot


# Product-scoped IDs from amazon-science/spot-diff, utils/id2class.py.
# In particular, pipe_fryum has 8=Small Cracks, 9=Other.
OTHER = {"candle":8, "cashew":9, "chewinggum":6, "fryum":8,
         "macaroni1":7, "macaroni2":7, "pipe_fryum":9}
MAX_ID = {**OTHER, "capsules":5, "pcb1":4, "pcb2":4, "pcb3":4, "pcb4":7}
MODES = ("zero","one")
METHODS = ("uniform","position","fixed","rank_pool","raw","rank","shift","contrast","toward")


def parse_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Merger:
    """Load only the frozen pre-shuffle LayerNorm and the two linear layers."""
    def __init__(self,root):
        cfg = parse_json(root/"config.json")
        v = cfg["vision_config"]
        if cfg["model_type"]!="qwen3_5" or (v["spatial_merge_size"],v["patch_size"])!=(2,16):
            raise ValueError("Expected dense Qwen3.5 with a 2x2 merger and 16-pixel patches")
        self.width = v["hidden_size"]
        files = sorted(root.glob("model*.safetensors.index.json"))
        if len(files)>1:
            raise ValueError("Ambiguous weight index")
        index = parse_json(files[0])["weight_map"] if files else None
        self.layers = {}
        for layer in ("norm","linear_fc1","linear_fc2"):
            pair = []
            for name in ("weight","bias"):
                key = "model.visual.merger."+layer+"."+name
                file = index[key] if index is not None else "model.safetensors"
                if Path(file).name!=file:
                    raise ValueError("Unexpected checkpoint path")
                with safe_open(str(root/file),framework="pt") as fh:
                    pair.append(fh.get_tensor(key).float())
            self.layers[layer] = tuple(pair)

    def __call__(self,x):
        if x.ndim!=2 or x.shape[1]!=self.width or len(x)%4:
            raise ValueError("Expected whole merger groups")
        v = F.layer_norm(x.float(),(self.width,),*self.layers["norm"],eps=1e-6)
        h = F.gelu(F.linear(v.reshape(-1,4*self.width),*self.layers["linear_fc1"]))
        return F.linear(h,*self.layers["linear_fc2"])


def read_view(path,pixels):
    with safe_open(str(path),framework="pt") as fh:
        meta = fh.metadata()
        x,z = [fh.get_tensor(k).float() for k in ("x","z")]
    grid = tuple(json.loads(meta["grid"]))
    if (grid[0]!=1 or grid[1]*grid[2]!=len(x) or len(x)!=4*len(z)
            or int(meta["max_pixels"])!=pixels):
        raise ValueError("Incompatible cached view")
    return x,z,grid


def centered_pool(prior):
    """Temperature 0.5. Each merger group receives its four subpatch weights."""
    if prior.ndim!=1 or len(prior)%4 or not len(prior):
        raise ValueError("Expected one logit per slot")
    a = (prior.double()/.5).softmax(0).view(-1,4).sum(1)
    return (a-1./len(a)).float()


def representations(gate,axis,merge,x,z,grid,score,reference,budget):
    desc = descriptor(score,grid,gate.patch,2)
    diff = compare(x,reference)
    fields = corrected(gate,x,desc,diff,grid)
    prior,rank = fields["prior"],fields["rank"]
    wp,wr = amplitude(prior,desc),amplitude(rank,desc)
    away = contrast_step(x,neighbors(x,grid,reference),wp,budget)
    # Shift all reranked weights together, keeping their merger slots and budget.
    steps = {"raw":update(x,wp,axis,budget), "rank":update(x,wr,axis,budget),
             "shift":update(x,shift_groups(wr,grid,2),axis,budget),
             "contrast":away, "toward":-away}
    fixed,rpool = centered_pool(prior),centered_pool(rank)
    base = standardize(z)
    out = {"uniform":base.mean(0), "position":raster(prior,grid).reshape(-1),
           "fixed":fixed@base, "rank_pool":rpool@base}
    for name,step in steps.items():
        out[name] = fixed@standardize(merge(x+step))
    return out


def identities(index):
    groups = defaultdict(list)
    with index.open(encoding="utf-8") as f:
        for item in map(json.loads,f):
            p = item["product"]
            if p not in MAX_ID:
                raise ValueError("Unexpected product")
            # Never select images by label, mask path or question type.
            groups[p].append({"id":item["id"]})
    ids = [r["id"] for rows in groups.values() for r in rows]
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("Invalid query list")
    return groups


@torch.inference_mode()
def encode(index,cache,maps,gate,axis,cfg,merge,out,*,reader=representations):
    groups = identities(index)
    settings = parse_json(cache/"config.json")
    expected = parse_json(cache/"complete.json")
    expert = parse_json(maps/"summary.json")
    if (settings["model_config_sha256"]!=cfg["model_config"] or settings["index_sha256"]!=digest(index)
            or settings["query_order"]!={p:fingerprint(r) for p,r in groups.items()}
            or expected["queries"]!=sum(map(len,groups.values()))
            or expert["encoder"]!=cfg["expert"] or expert["source_calibration"]!=cfg["levels"]):
        raise ValueError("Weights, sample order or map calibration mismatch")
    out.mkdir()
    replay = []
    for p,rows in sorted(groups.items()):
        values = defaultdict(list)
        scores = {mode:maps_for(maps,p,rows,mode)[0] for mode in MODES}
        root = cache/"views"
        ref = read_view(root/(p+"_support.safetensors"),cfg["pixels"])[0]
        grids = set()
        for i in range(len(rows)):
            x,z,grid = read_view(root/(p+"_"+str(i)+".safetensors"),cfg["pixels"])
            grids.add(grid)
            pred = merge(x)
            err = float((pred-z).norm()/z.norm().clamp_min(1e-9))
            if not np.isfinite(err) or err>2e-4:
                raise ValueError("Merge replay failed. Use CPU float32 caches. Relative error "+str(err))
            replay.append(err)
            for mode in MODES:
                r = ref if mode=="one" else None
                reps = reader(gate,axis,merge,x,z,grid,scores[mode][i],r,cfg["budget"])
                for method,vector in reps.items():
                    values[mode+"."+method].append(vector)
        if len(grids)!=1:
            raise ValueError("Position diagnostic requires a shared native grid per product")
        data = {k:torch.stack(v).contiguous() for k,v in values.items()}
        if not all(torch.isfinite(v).all() for v in data.values()):
            raise ValueError("Nonfinite representation")
        save_file(data,str(out/(p+".safetensors")),metadata={"rows":fingerprint(rows),
                  "grid":json.dumps(next(iter(grids)))})
        print(out.name,p,len(rows),flush=True)
    record = dict(index_sha256=digest(index),queries=len(replay),max_replay=max(replay),
                  mean_replay=mean(replay),products=sorted(groups),temperature=.5)
    (out/"complete.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return record


def dominant_type(product,mask):
    if mask.ndim!=2 or mask.dtype.kind not in "ui" or mask.min()<0 or mask.max()>MAX_ID[product]:
        raise ValueError("Expected native VisA class IDs, not a binary or RGB rendering")
    pixels = np.bincount(mask.ravel().astype(np.int64,copy=False))[1:]
    if not pixels.size or not pixels.sum():
        raise ValueError("Empty defect mask for abnormal query")
    key = int(pixels.argmax()+1)
    return dict(key=key,purity=float(pixels.max()/pixels.sum()),
                other=key==OTHER.get(product),pure=int(np.count_nonzero(pixels))==1)


def read_classes(index,images):
    labels = {}
    for product,rows in load_pilot(index).items():
        y = []
        for row in rows:
            if not row["gt"]:
                y.append(None)
                continue
            with Image.open(images/row["mask"]) as im:
                y.append(dominant_type(product,np.asarray(im)))
        labels[product] = y
    return labels


def match_rows(gallery,queries,purity):
    """Identify the SAME comparisons for all methods, without peeking at scores."""
    def eligible(r):
        return r is not None and not r["other"] and r["purity"]>=purity
    ids = [i for i,g in enumerate(gallery) if eligible(g)]
    matches = []
    for j,q in enumerate(queries):
        if not eligible(q):
            continue
        y = [q["key"]==gallery[i]["key"] for i in ids]
        if any(y) and not all(y):
            matches.append((j,y))
    counts = dict(gallery=len(ids),queries=sum(map(eligible,queries)),usable=len(matches),
                  comparisons=sum(sum(y)*(len(y)-sum(y)) for _,y in matches))
    return ids,matches,counts


def compare_types(a,b,ids,matches):
    # Rectangular similarity matrix, no target-label training or probe fit.
    score = F.normalize(b.double(),dim=-1)@F.normalize(a[ids].double(),dim=-1).T
    return [auc(score[j].numpy(),y) for j,y in matches]


def audit_splits(a,b):
    if set(a)!=set(b):
        raise ValueError("Product mismatch")
    def ids(groups):
        return {r["id"] for rows in groups.values() for r in rows}
    if ids(a)&ids(b):
        raise ValueError("Query and gallery IDs overlap")
    for p in a:
        if a[p][0]["reference"]!=b[p][0]["reference"]:
            raise ValueError("Reference draw differs")


def load_bank(banks,p,rows):
    with safe_open(str(banks/(p+".safetensors")),framework="pt") as f:
        info = f.metadata()
        if info["rows"]!=fingerprint(rows):
            raise ValueError("Feature bank order mismatch")
        data = {k:f.get_tensor(k) for k in f.keys()}
    if any(len(t)!=len(rows) or not torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Incomplete feature bank")
    return data,info["grid"]


def evaluate(indices,images,out,*,methods_list=METHODS,extra_pairs=None):
    folders = [out/n for n in ("gallery","queries")]
    prep = [parse_json(path/"complete.json") for path in folders]
    if any(a["index_sha256"]!=digest(path) for a,path in zip(prep,indices)):
        raise ValueError("Index has changed since feature extraction")
    groups = [load_pilot(path) for path in indices]
    audit_splits(*groups)
    labels = [read_classes(idx,images) for idx in indices]
    report = {"prepared":prep,"counts":[], "thresholds":{}}
    for lab in labels:
        items = [v for values in lab.values() for v in values if v]
        report["counts"].append({"abnormal":len(items),"pure":sum(v["pure"] for v in items),
                                 "other":sum(v["other"] for v in items),
                                 "dominant":{p:dict(Counter(r["key"] for r in records if r))
                                             for p,records in lab.items()}})
    for purity in (.9,1.):
        products = {}
        values = defaultdict(list)
        for p in sorted(groups[0]):
            ids,matches,counts = match_rows(labels[0][p],labels[1][p],purity)
            products[p] = {"counts":counts}
            if not matches:
                continue
            (a,ga),(b,gb) = [load_bank(folder,p,g[p]) for folder,g in zip(folders,groups)]
            if ga!=gb:
                raise ValueError("Positions do not match within product")
            for mode in MODES:
                methods = {}
                for method in methods_list:
                    name = mode+"."+method
                    scores = compare_types(a[name],b[name],ids,matches)
                    methods[method] = mean(scores)
                    values[name].append(mean(scores))
                products[p][mode] = methods
        result = {"per_product":products,
                  "counts":{k:sum(v["counts"][k] for v in products.values())
                            for k in ("gallery","queries","usable","comparisons")},
                  "macro":{k:mean(v) for k,v in values.items()},"paired":{}}
        contrasts = [(m,"fixed") for m in methods_list if m!="fixed"]
        contrasts += ([("rank","shift"),("rank","raw"),("contrast","toward"),("rank","rank_pool")]
                      if extra_pairs is None else extra_pairs)
        if values:
            for mode in MODES:
                for u,v in contrasts:
                    delta = np.subtract(values[mode+"."+u],values[mode+"."+v])
                    result["paired"][mode+"."+u+"-"+v] = boot(delta)
        report["thresholds"][str(purity)] = result
    return report


def main(args):
    torch.set_num_threads(args.threads)
    out = args.output
    if not args.score_only:
        gate,axes,cfg = load_gate(args.gate,"cpu")
        if digest(args.model/"config.json")!=cfg["model_config"]:
            raise ValueError("Model and gate disagree")
        merge = Merger(args.model)
        out.mkdir(parents=True,exist_ok=False)
        for name,idx,cache,maps in zip(("gallery","queries"),args.index,args.baseline,args.maps):
            encode(idx,cache,maps,gate,axes["task"],cfg,merge,out/name)
        (out/"settings.json").write_text(json.dumps({"model":cfg["model_config"],
            "gate_sha256":digest(args.gate),"methods":METHODS,"budget":cfg["budget"]},indent=2),encoding="utf-8")
    elif not (out/"settings.json").is_file():
        raise ValueError("Both frozen banks are required before scoring")
    report = evaluate(args.index,args.images,out)
    with (out/"report.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for purity,r in report["thresholds"].items():
        print(purity,r["counts"],r["paired"].get("one.rank-fixed"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--gate",type=Path)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--index",nargs=2,metavar=("GALLERY","QUERIES"),type=Path,required=True)
    p.add_argument("--maps",nargs=2,type=Path)
    p.add_argument("--baseline",nargs=2,type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args = p.parse_args()
    if not args.score_only and not all((args.model,args.gate,args.maps,args.baseline)):
        p.error("Preparing banks requires model, gate, maps and both baseline caches")
    if args.threads<1:
        p.error("Expected positive threads")
    main(args)
