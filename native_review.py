"""Review a single image with a trained Qwen channel adapter and a separate heat field.

Run on one episode from an audited FreshDataset, or pass an image, a calibrated
floating-point .npy / .npz score map and an optional normal reference. The
model never reads an RGB overlay, a defect mask or a list of candidate labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build_visa import digest
from channel_bridge import qwen_pass
from channel_writer import KINDS
from fresh_index import write_json
from fresh_load import FreshDataset
from qwen_language import NAMES,Qwen,read_rgb,triad
from writer_eval import load


def read_field(path):
    if path.suffix.lower()==".npz":
        with np.load(path,allow_pickle=False) as blob:
            field = blob["score"]
    elif path.suffix.lower()==".npy":
        field = np.load(path,allow_pickle=False)
    else:
        raise ValueError("Supply raw numeric scores, not a colorized image")
    if (field.ndim!=2 or not field.size or field.dtype.kind!="f" or not np.isfinite(field).all()
            or field.min()<0 or field.max()>1):
        raise ValueError("Expected a nonempty finite floating point score grid in [0,1]")
    return torch.from_numpy(field.astype(np.float32))


def sample(args,settings):
    if args.root:
        if args.image or args.heat or args.reference or args.product:
            raise ValueError("Use exactly one input source")
        ds = FreshDataset(args.root,settings["expert"],args.shots)
        if not 0<=args.index<len(ds):
            raise ValueError("Sample index out of bounds")
        data = ds[args.index]
        stats = json.loads((ds.root/"heatmaps"/ds.expert/"complete.json").read_text(encoding="utf8"))
        if not np.allclose(settings["calibration"][ds.mode],stats["quantiles"][ds.mode],rtol=1e-5,atol=1e-7):
            raise ValueError("Different expert scale")
        return data
    if not args.image or not args.product or not args.heat or bool(args.reference)!=bool(args.shots):
        raise ValueError("Provide --image --product --heat and a --reference only for one shot")
    data = dict(id="custom",image=read_rgb(args.image),product=args.product,score=read_field(args.heat))
    if args.shots:
        if digest(args.image)==digest(args.reference):
            raise ValueError("The normal must be independent of the query")
        data["reference"] = read_rgb(args.reference)
    return data


@torch.no_grad()
def review(net,head,item,verify=True):
    shots = int("reference" in item)
    question = triad(item["product"],shots)
    images = [item["image"]]+([item["reference"]] if shots else [])
    batch = net.inputs(images,question)
    grid = batch.image_grid_thw.tolist()
    count = grid[0][1]*grid[0][2]//4
    def direct():
        return net.model(**batch,use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1].float()
    baseline = direct()
    with qwen_pass(net.merger,head,item["score"],images[0].size,grid) as capture:
        edited = direct()
    def choice(logits):
        values = net.score(logits)
        score = values["logits"]
        return dict(**values,yes_minus_no=score["A"]-score["B"],forced_defect=values["choice"]=="A")
    result = dict(id=item["id"],question=question,shots=shots,query_patches=count*4,
                  grids=grid,heat_shape=list(item["score"].shape),rgb=choice(baseline),adapted=choice(edited))
    if verify:
        with qwen_pass(net.merger,head,None,images[0].size,grid) as raw:
            inactive = direct()
        if not torch.equal(baseline,inactive):
            raise ValueError("Missing expert must bypass the writer exactly")
        if not torch.equal(raw.projected[count:],capture.projected[count:]):
            raise ValueError("Normal reference was modified")
        views = net.encode_group(batch.pixel_values,batch.image_grid_thw)
        ctx = net.context(batch,views)
        changed = head.apply_view(views[0],item["score"],views[1].before if shots else None)
        merged = net.merger(torch.cat([changed]+[v.before for v in views[1:]]))
        other = net.forward(ctx,merged[:count])
        rel = float((edited-other).norm()/edited.norm().clamp_min(1e-8))
        diff = float((capture.projected-merged).abs().max())
        tol = 2e-4 if net.device.type=="cpu" else .035
        if not rel<=tol or net.score(other)["choice"]!=net.score(edited)["choice"]:
            raise ValueError("Hook differs from explicit query replay")
        ratio = (changed.float()-views[0].before.float()).norm(dim=-1)/views[0].before.float().norm(dim=-1).clamp_min(1e-8)
        result["checks"] = dict(relative_logit_error=rel,projection_max_abs=diff,
                                max_token_ratio=float(ratio.max()),same_option=True,
                                top1_equal=bool(other.argmax()==edited.argmax()),
                                untouched_support=True,no_map_equal=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--writers",required=True,type=Path)
    p.add_argument("--head",choices=KINDS,default="joint")
    p.add_argument("--shots",nargs="+",type=int,choices=(0,1),default=[0])
    p.add_argument("--root",type=Path)
    p.add_argument("--index",type=int,default=0)
    for name in ("image","heat","reference","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--product",choices=sorted(NAMES))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--skip-check",action="store_true")
    args = p.parse_args()
    shots = args.shots
    if len(set(shots))!=len(shots) or (not args.root and len(shots)!=1) or args.threads<1:
        raise ValueError("One physical heatmap can only represent its own shot protocol")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    head,cfg = load(args.writers,args.head,args.device)
    if digest(args.model/"config.json")!=cfg["model_config"]:
        raise ValueError("Different model family or size")
    net = Qwen(args.model,args.device,cfg["pixels"])
    results = []
    for k in shots:
        args.shots = k
        row = sample(args,cfg)
        result = review(net,head,row,verify=not args.skip_check)
        result.update(expert=cfg["expert"],writer=cfg["kind"],model=args.model.name,
                      adapter_sha256=digest(args.writers/args.head/"adapter.safetensors"))
        print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        results.append(result)
    if args.output:
        write_json(args.output,results)


if __name__=="__main__":
    main()
