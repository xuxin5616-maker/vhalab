"""Build per-query score maps for strict 0-shot, group 0-shot and fixed 1-shot.

These are simple cosine-distance controls, not replications of MuSc or PatchCore.
The scoring functions do not accept labels. Class-independent map calibration is
frozen on separate MVTec normal images before VisA scoring.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from build_pilot import PRODUCTS, dino_input, load_rows
from build_visa import load_pilot
from registration import register
from semantic_pilot import discrimination


MODES = ("zero", "group", "one")


class Extract:
    def __init__(self, encoder, weights, device):
        self.encoder, self.device = encoder, device
        if encoder == "dino":
            from transformers import Dinov2Model
            self.model = Dinov2Model.from_pretrained(weights, local_files_only=True, use_safetensors=True)
            self.grid = 32
        elif encoder == "rn18":
            from torchvision.models import resnet18
            self.model = resnet18(weights=None)
            self.model.load_state_dict(load_file(str(weights/"model.safetensors")), strict=True)
            self.grid = 28
        elif encoder == "texture":
            self.model = None
            self.grid = 32
            return
        else:
            raise ValueError(encoder)
        self.model.eval().requires_grad_(False).to(device)

    @torch.no_grad()
    def __call__(self, path):
        x = dino_input(path).unsqueeze(0).to(self.device)
        if self.encoder=="texture":
            return texture(x)
        m = self.model
        if self.encoder == "dino":
            out = m(pixel_values=x).last_hidden_state[0, 1:]
        else:
            x = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))
            mid = m.layer2(x)
            late = m.layer3(mid)
            a = F.avg_pool2d(mid, 3, 2, 1, count_include_pad=False)
            b = F.avg_pool2d(late, 3, 1, 1, count_include_pad=False)
            out = torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)[0].flatten(1).T
        if out.shape != (self.grid**2, 384):
            raise ValueError("Unexpected feature shape")
        return F.normalize(out.float(), dim=-1)


def texture(x):
    """Weight-free RGB and unoriented gradient histograms on 14-pixel cells."""
    if tuple(x.shape)!=(1,3,448,448):
        raise ValueError("Expected a single 448-pixel photo")
    rgb = x*x.new_tensor([.229,.224,.225])[None,:,None,None]+x.new_tensor(
        [.485,.456,.406])[None,:,None,None]
    gray = (rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    padded = F.pad(gray,(1,1,1,1),mode="reflect")
    dx = padded[:,:,1:-1,2:]-padded[:,:,1:-1,:-2]
    dy = padded[:,:,2:,1:-1]-padded[:,:,:-2,1:-1]
    angle = torch.arange(9,device=x.device,dtype=x.dtype)[None,:,None,None]*(torch.pi/9)
    response = (dx*angle.cos()+dy*angle.sin()).abs()
    hist = F.avg_pool2d(response,7,7)
    color = F.avg_pool2d(rgb,7,7)
    std = (F.avg_pool2d(rgb.square(),7,7)-color.square()).clamp_min(0).sqrt()
    # 2 x 2 subcells per location, retain absolute brightness and contrast.
    features = F.pixel_unshuffle(torch.cat([color,3*std,4*hist],dim=1),2)
    return F.normalize(features[0].flatten(1).T.float(),dim=-1)


def distance(x, refs, k=3):
    return 1-(x @ refs.T).topk(k, dim=1).values.mean(1)


@torch.no_grad()
def maps(features, support, side, include_group=True):
    """[N,tokens,D] and [tokens,D] -> three maps [N,side,side].

    zero uses only the image itself, ignoring a 5x5 neighborhood. one uses
    exactly one fixed training normal. group uses unlabeled peers and is
    transductive. Each image is excluded from its own peer search.
    """
    n, count, dim = features.shape
    if n < (4 if include_group else 1) or side*side != count or support.shape != (count, dim) or side < 6:
        raise ValueError("Expected matched grids and at least 4 queries")
    idx = torch.arange(count, device=features.device)
    coords = torch.stack((idx//side, idx % side), dim=1)
    near = (coords[None]-coords[:, None]).abs().amax(-1) <= 2
    sums = defaultdict(list)
    for i, x in enumerate(features):
        within = (x @ x.T).masked_fill(near, -torch.inf)
        sums["zero"].append(1-within.topk(3, dim=1).values.mean(1))
        sums["one"].append(distance(x, support))
        if not include_group:
            continue
        nearest = []
        for part in torch.cat((features[:i], features[i+1:])).split(4):
            # Each neighbor contributes only its nearest patch.
            nearest.append(1-(x[None] @ part.transpose(1, 2)).amax(2))
        sums["group"].append(torch.cat(nearest).topk(3, dim=0, largest=False).values.mean(0))
    return {name: torch.stack(items).reshape(n, side, side).cpu().clamp(0, 2) for name, items in sums.items()}


@torch.no_grad()
def calibration(extract, root, manifest):
    levels = defaultdict(list)
    for product in PRODUCTS:
        rows = load_rows(root, product, manifest)
        normal = [root/v for v, _, tag in rows if tag != "example"]
        # One support image plus 16 other normal images. Labels of the target
        # products and target score distributions are never used here.
        bank = torch.stack([extract(p) for p in normal[:17]])
        scores = maps(bank[1:], bank[0], extract.grid)
        for key in MODES:
            levels[key].append(torch.quantile(scores[key].flatten(), torch.tensor([0.5, 0.99])))
        print("Calibrated on", product, flush=True)
    return {key: torch.stack(value).mean(0) for key, value in levels.items()}


def calibrate(x, levels):
    q50, q99 = levels
    if not q99 > q50:
        raise ValueError("Invalid calibration")
    return torch.sigmoid(2*(x-q99)/(q99-q50))


def mask_coverage(row, root, side=24):
    if row["mask"] is None:
        return torch.zeros(side, side)
    with Image.open(root/row["mask"]) as m, Image.open(root/row["image"]) as im:
        if m.size != im.size:
            raise ValueError("Mask has different geometry")
        # Raw VisA masks may be multiclass. Any non-zero class is anomalous.
        a = torch.from_numpy(np.array(m))
        fg = a.ne(0)
        if a.ndim == 3:
            fg = fg[..., :3].any(-1)
        if not fg.any():
            raise ValueError("Empty defect mask")
        return register(fg.float(), im.size, (side, side))[0]


def report(scores, gt, labels):
    # Common grid, common GT definition for both encoders. The top 1% score
    # uses native detector cells. Use uncalibrated distances for ranking.
    n, side, _ = scores.shape
    image = scores.flatten(1).topk((side*side+99)//100, dim=1).values.mean(1)
    common = torch.stack([register(m, (side, side), (24, 24))[0] for m in scores])
    keep = (gt >= 0.01) | (gt < 1e-6)
    loc = discrimination(common[keep], gt[keep] >= 0.01) if (gt >= 0.01).any() else None
    return {"image_auc": discrimination(image, labels)["auc"], "patch_ap": loc["ap"] if loc else None,
            "positive_cells": int((gt >= 0.01).sum()), "count": n}


def fingerprint(rows):
    return sha256(json.dumps([r["id"] for r in rows], separators=(",", ":")).encode()).hexdigest()


def compute(args):
    torch.set_num_threads(args.threads)
    groups = load_pilot(args.index)
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    extract = Extract(args.encoder, args.weights, args.device)
    if args.source_calibration:
        locked = json.loads(args.source_calibration.read_text(encoding="utf-8"))
        if locked["encoder"]!=args.encoder or set(locked["source_calibration"])!=set(MODES):
            raise ValueError("Wrong source calibration")
        levels = {m:torch.tensor(v,dtype=torch.float32) for m,v in locked["source_calibration"].items()}
    else:
        levels = calibration(extract, args.source, args.source_manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = []
    for product, rows in sorted(groups.items()):
        ref = extract(args.images/rows[0]["reference"])
        x = torch.stack([extract(args.images/r["image"]) for r in rows])
        raw = maps(x, ref, extract.grid)
        scored = {k: calibrate(raw[k], levels[k]) for k in MODES}
        # All heatmaps have been produced before loading target pixel masks.
        gt = torch.stack([mask_coverage(r, args.images) for r in rows])
        y = torch.tensor([r["gt"] for r in rows])
        if not torch.equal(gt.flatten(1).amax(1) > 0, y.bool()):
            raise ValueError("Target mask and label disagree")
        out = dict(gt=gt, labels=y, **scored, **{"raw_"+k: v for k, v in raw.items()})
        save_file(out, str(args.output/(product+".safetensors")),
                  metadata={"rows": fingerprint(rows), "encoder": args.encoder})
        for key in MODES:
            metrics.append(dict(product=product, mode=key, **report(raw[key], gt, y)))
        print("Scored", product, len(rows), flush=True)
    summary = {}
    for key in MODES:
        subset = [row for row in metrics if row["mode"] == key]
        summary[key] = {name: mean(r[name] for r in subset if r[name] is not None)
                        for name in ("image_auc", "patch_ap")}
        summary[key]["ap_products"] = sum(r["patch_ap"] is not None for r in subset)
    result = {"encoder": args.encoder, "source_calibration": {k:v.tolist() for k,v in levels.items()},
              "macro": summary, "metrics": metrics}
    with (args.output/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "images", "weights", "source", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-calibration",type=Path,help="Reuse identical source-normal constants on a later cohort")
    parser.add_argument("--encoder", choices=("dino", "rn18", "texture"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    compute(parser.parse_args())
