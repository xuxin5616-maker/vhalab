"""AnomalyDINO-style controlled 1-shot expert and sensitivity to support choice.

Independent reproduction of the 'force_no_mask_no_rotation' ablation. Use HF
DINOv2-S, PIL and exact cosine search in PyTorch, not the upstream implementation
or official scores. See https://github.com/dammsi/AnomalyDINO .
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from check_visa_files import read as content
from registration import register
from semantic_pilot import discrimination
from visa_experts import fingerprint, load_pilot, mask_coverage


def image_tensor(image, edge=448, patch=14):
    """Short edge resized to 448, crop bottom/right to complete patches.

    Return the actual crop extent for the inverse map. Padding is never
    interpreted as evidence, including a partial border in the final cell.
    """
    w, h = image.size
    if edge % patch or edge <= 0:
        raise ValueError("Edge must be a positive multiple of the patch size")
    rw, rh = (edge, h*edge//w) if w < h else (w*edge//h, edge)
    cw, ch = rw//patch*patch, rh//patch*patch
    resized = image.convert("RGB").resize((rw, rh), Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.array(resized)[:ch, :cw]).permute(2, 0, 1).float()/255
    x = (x-x.new_tensor([0.485, 0.456, 0.406])[:,None,None])/x.new_tensor([0.229, 0.224, 0.225])[:,None,None]
    return x.contiguous(), (ch//patch, cw//patch), (0., 0., w*cw/rw, h*ch/rh)


@torch.no_grad()
def extract(net, path, device):
    with Image.open(path) as im:
        x, shape, box = image_tensor(im)
        size = im.size
    out = net(pixel_values=x[None].to(device)).last_hidden_state[0, 1:]
    if out.shape != (shape[0]*shape[1], 384):
        raise ValueError("Expected normalized final DINOv2-S/14 patch features")
    return F.normalize(out.float(), dim=-1), shape, box, size


def score(query, reference):
    x, shape, box, size = query
    # Unit-vector nearest neighbor corresponds to squared L2 divided by two.
    d = (1-(x @ reference.T).amax(1)).clamp(0, 2)
    image = d.topk(max(1, len(d)//100)).values.mean()
    common, valid = register(d.reshape(shape).cpu()/2, size, (24,24), source_box=box)
    return float(image), 2*common, valid


def one_reference_metrics(image, heat, valid, gt, y):
    keep = ((gt >= .01) | (gt < 1e-6)) & (valid >= .99999)
    return {"image_auc":discrimination(image, y)["auc"],
            "patch_ap":discrimination(heat[keep], gt[keep]>=.01)["ap"],
            "omitted_positive_cells":int(((gt>=.01)&~keep).sum()),
            "coverage":float(valid.mean())}


def run(args):
    from transformers import Dinov2Model
    groups = load_pilot(args.index)
    refs = defaultdict(list)
    with args.draws.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row["id"].startswith("VisA/"+row["product"]+"/train/good/"):
                raise ValueError("Support is not a same-product training normal")
            refs[row["product"]].append(row)
    seeds = [r["seed"] for r in next(iter(refs.values()))]
    if len(seeds)<2 or len(set(seeds))!=len(seeds):
        raise ValueError("Need at least two different draws")
    torch.set_num_threads(args.threads)
    model = Dinov2Model.from_pretrained(args.weights, local_files_only=True, use_safetensors=True)
    model.eval().requires_grad_(False).to(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = []
    known = set()
    lookup = {}
    with (args.index.parent/"references.jsonl").open(encoding="utf-8") as f:
        for l in f:
            row = json.loads(l)
            if row["gt"] == 0:
                lookup[row["id"]] = row["image"]
    for p, rows in sorted(groups.items()):
        draws = refs[p]
        if ([r["seed"] for r in draws] != seeds or draws[0]["reference"] != rows[0]["reference"]
                or any(lookup.get(r["id"]) != r["reference"] for r in draws)):
            raise ValueError("Reference selection differs from the fixed index")
        for path in [r["image"] for r in rows]+[r["reference"] for r in draws]:
            sha,_ = content(args.images,path)
            if sha in known:
                raise ValueError("Duplicate image across experiments")
            known.add(sha)
        normal = [extract(model, args.images/r["reference"], args.device)[0] for r in draws]
        results = []
        for row in rows:
            q = extract(model, args.images/row["image"], args.device)
            # Independent one-reference searches. Never concatenate the supports.
            results.append([score(q,s) for s in normal])
        image = torch.tensor([[r[0] for r in qs] for qs in results])
        heat = torch.stack([torch.stack([r[1] for r in qs]) for qs in results])
        valid = torch.stack([qs[0][2] for qs in results])
        gt = torch.stack([mask_coverage(row,args.images) for row in rows])
        y = torch.tensor([r["gt"] for r in rows])
        for j, seed in enumerate(seeds):
            entry = one_reference_metrics(image[:,j], heat[:,j], valid, gt, y)
            metrics.append(dict(product=p, seed=seed, n=len(rows), **entry))
        data = {"image":image, "distance":heat, "valid":valid, "labels":y, "gt":gt}
        save_file(data, str(args.output/(p+".safetensors")),
                  metadata={"rows":fingerprint(rows), "draws":json.dumps(draws)})
        print("Completed",p,flush=True)

    def means(items):
        return {k:mean(r[k] for r in items) for k in ("image_auc", "patch_ap", "coverage")}

    by_seed = [dict(seed=seed, **means([m for m in metrics if m["seed"] == seed])) for seed in seeds]
    by_class = {}
    for p in sorted(groups):
        subset = [r for r in metrics if r["product"]==p]
        scores = [r["image_auc"] for r in subset]
        by_class[p] = dict(**means(subset), low=min(scores), high=max(scores), sd=stdev(scores))
    overall = means(metrics)
    sd = {k:stdev(r[k] for r in by_seed) for k in ("image_auc", "patch_ap")}
    result = dict(draws=seeds, count=len(known), macro=overall, macro_sd_across_draws=sd, by_draw=by_seed,
                  by_class=by_class, metrics=metrics)
    with (args.output/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(overall, sd, flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "weights", "index", "draws", "output"):
        cli.add_argument("--"+name, required=True, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--threads", type=int, default=4)
    run(cli.parse_args())
