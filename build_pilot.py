"""Local research pilot. No data or weights are bundled or downloaded.

Requires a licensed MVTec AD tree, native vision weights, and (for the stand-in
expert only) a local facebook/dinov2-small safetensors folder and transformers.
This labeled source-category experiment is not an official zero-shot AD protocol.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from frozen_towers import Tower, rgb
from registration import register


PRODUCTS = ("bottle", "hazelnut", "carpet", "tile")


def subset(root, product):
    """Produce a fixed list, stratifying anomalous images by defect name."""
    def choose(prefix, n):
        choices = sorted(p.relative_to(root).as_posix() for p in (root/product/prefix).glob("*.png"))
        return random.Random("pilot-91/"+product+"/"+prefix).sample(choices, n)

    rows = []
    for i, v in enumerate(choose("train/good", 20)):
        rows.append((v, None, "bank" if i < 16 else "calibration"))
    rows.extend((v, None, "example") for v in choose("test/good", 20))
    faults = sorted(p.name for p in (root/product/"test").iterdir() if p.is_dir() and p.name != "good")
    for j, name in enumerate(faults):
        for v in choose("test/"+name, 20//len(faults)+int(j < 20 % len(faults))):
            rows.append((v, v.replace("/test/", "/ground_truth/").replace(".png", "_mask.png"), "example"))
    if len(rows) != 60 or len(set(v for v, _, _ in rows)) != 60:
        raise ValueError("Empty defect folders or duplicate paths")
    if not all((root/m).is_file() for _, m, _ in rows if m):
        raise ValueError("Missing defect masks")
    return rows


def signature(rows):
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_rows(root, name, manifest=None):
    if manifest is None:
        return subset(root, name)
    items = json.loads(manifest.read_text(encoding="utf-8"))
    rows = [(r["image"], r["mask"], r["role"]) for r in items if r["category"] == name]
    if len(rows) != 60 or [r for _, _, r in rows] != ["bank"]*16 + ["calibration"]*4 + ["example"]*40:
        raise ValueError("Wrong experiment subset")
    if len(set(v for v, _, _ in rows)) != len(rows):
        raise ValueError("Duplicate samples")
    for v, m, _ in rows:
        for path in (v, m):
            if path and (root.resolve() not in (root/path).resolve().parents or not (root/path).is_file()):
                raise ValueError("Missing image or invalid manifest path")
    return rows


def dino_input(path):
    with Image.open(path) as im:
        a = np.array(im.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))
    t = torch.from_numpy(a).float()/255.
    mean, std = t.new_tensor([0.485, 0.456, 0.406]), t.new_tensor([0.229, 0.224, 0.225])
    return ((t-mean)/std).permute(2, 0, 1).contiguous()


@torch.no_grad()
def stand_in(model, rows, root, device):
    """Independent DINOv2 nearest-normal cosine score. This does not reproduce MuSc."""
    def tokens(v):
        out = model(pixel_values=dino_input(root/v)[None].to(device))
        x = out.last_hidden_state[0, 1:].float()
        if x.shape != (1024, 384):
            raise ValueError("Expected DINOv2-S/14 on 448x448")
        return F.normalize(x, dim=-1)

    bank = torch.cat([tokens(v) for v, _, role in rows if role == "bank"])
    scores = []
    for v, _, role in rows:
        if role == "bank":
            continue
        similarity = tokens(v) @ bank.T
        scores.append((1-similarity.topk(3, -1).values.mean(-1)).reshape(32, 32).cpu())
    scores = torch.stack(scores)
    # The four held-back normal references set an absolute scale for this product.
    q50, q99 = torch.quantile(scores[:4].flatten(), torch.tensor([0.50, 0.99]))
    if q99-q50 <= 1e-6:
        raise ValueError("Degenerate score calibration")
    maps = torch.sigmoid(2*(scores[4:]-q99)/(q99-q50))
    return {"scores": maps, "quantiles": torch.stack([q50, q99]), "distances": scores[4:]}


@torch.no_grad()
def visual(model, rows, root):
    before, gt, labels = [], [], []
    for v, mask, role in rows:
        if role != "example":
            continue
        before.append(model.prefix(rgb(root/v), [0])[0].cpu())
        labels.append(int(mask is not None))
        target = torch.zeros(384, 384)
        if mask is not None:
            with Image.open(root/mask) as image, Image.open(root/v) as source:
                if image.size != source.size:
                    raise ValueError("Ground truth / image size mismatch")
                pixels = torch.from_numpy(np.array(image.convert("L"))).float().gt(0).float()
                if not pixels.any():
                    raise ValueError("Empty foreground in positive mask")
                target = register(pixels, image.size, (384, 384))[0]
        p = model.patch
        coverage = F.avg_pool2d(target[None], p, p).flatten()[model.order.cpu()]
        gt.append(coverage)
        if len(gt) % 10 == 0:
            print(f"  visual features {len(gt)}/40", flush=True)
    return {"features": torch.cat(before), "gt": torch.stack(gt), "labels": torch.tensor(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=("expert", "onevision", "qwen35"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--products", nargs="+", choices=PRODUCTS, default=PRODUCTS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.part == "expert":
        from transformers import Dinov2Model
        model = Dinov2Model.from_pretrained(args.model, local_files_only=True, use_safetensors=True)
        model.eval().requires_grad_(False).to(args.device)
    else:
        model = Tower(args.part, args.model).to(args.device)
    args.cache.mkdir(parents=True, exist_ok=True)
    for product in args.products:
        rows = load_rows(args.dataset, product, args.manifest)
        name = args.cache/(args.part+"_"+product+".safetensors")
        meta = dict(part=args.part, product=product, rows=signature(rows), version="1")
        if name.exists():
            with safe_open(str(name), framework="pt") as f:
                if f.metadata() != meta:
                    raise ValueError("Mismatched cache. Use a separate output directory")
            print("Cached", args.part, product, flush=True)
            continue
        print("Extracting", args.part, product, flush=True)
        result = (stand_in(model, rows, args.dataset, args.device) if args.part == "expert"
                  else visual(model, rows, args.dataset))
        save_file({k: v.contiguous() for k, v in result.items()}, str(name), metadata=meta)
        print("Processed", product, flush=True)


if __name__ == "__main__":
    main()
