"""Cache source RGB features and order-controlled gradients of P(yes) vs P(no).

Only the fit half can provide gradients for the task direction. Other source
images are reserved to check the trained gate. No target information required.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from build_pilot import PRODUCTS, load_rows, signature
from qwen_language import Qwen, read_rgb, triad
from registration import register
from task_alignment import pack_grid


def split(seed, n):
    if not 1 <= n <= 10:
        raise ValueError("Select one to ten cases per label for gradient extraction")
    rng = torch.Generator().manual_seed(seed)
    groups = {}
    for start in [0,20]:
        order = torch.randperm(20, generator=rng).tolist()
        for k,i in enumerate(order):
            groups[start+i] = "grad" if k < n else ("train" if k < 10 else "validate")
    return groups


def coverage(image, mask_path, grid):
    t,h,w = grid
    assert t == 1
    if mask_path is None:
        return torch.zeros(h*w)
    with Image.open(mask_path) as m:
        if image.size != m.size:
            raise ValueError("GT not in RGB coordinates")
        fg = torch.from_numpy(np.array(m)).ne(0)
        if fg.ndim==3:
            fg = fg[...,:3].any(-1)
        data = fg.float()
    if not data.sum():
        raise ValueError("Empty source defect mask")
    return pack_grid(register(data, image.size, (w,h))[0], 2)


def derivative(net, image, view, product, reverse):
    batch = net.inputs([image], triad(product, 0, reverse))
    ctx = net.context(batch, [view])
    x = view.before.detach().requires_grad_(True)
    logits = net.forward(ctx, net.merger(x))
    a,b = net.letters["A"],net.letters["B"]
    # Swap the sign when option B stands for the affirmative answer.
    m = (logits[b]-logits[a]) if reverse else (logits[a]-logits[b])
    grad, = torch.autograd.grad(m, x)
    if not 0 < grad.float().norm() < float("inf"):
        raise ValueError("Invalid gradient at merger input")
    return m.detach().float().cpu(), grad.detach().float().cpu()


@torch.no_grad()
def support_margin(net, image, view, product, support_image, support_view):
    """For a diagnostic source threshold only. No 1-shot gradients enter fitting."""
    batch = net.inputs([image,support_image],triad(product,1))
    views = net.encode_group(batch.pixel_values,batch.image_grid_thw) if net.pair_native else [view,support_view]
    ctx = net.context(batch,views)
    values = net.forward(ctx)
    return (values[net.letters["A"]]-values[net.letters["B"]]).detach().float().cpu()


def run(args):
    torch.set_num_threads(args.threads)
    net = Qwen(args.model, args.device, args.pixels)
    sha = sha256((args.model/"config.json").read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for j,product in enumerate(PRODUCTS):
        rows = load_rows(args.dataset, product, args.manifest)
        assignment = split(args.seed+j, args.grad_per_label)
        entries = [(name,mask) for name,mask,role in rows if role=="example"]
        if [int(bool(m)) for _,m in entries] != [0]*20+[1]*20:
            raise ValueError("Invalid source stratification")
        identity = {"model_config":sha, "rows":signature(rows), "reference":rows[0][0],
                    "product":product, "pixels":str(args.pixels), "seed":str(args.seed),
                    "grad_per_label":str(args.grad_per_label), "width":str(net.width),
                    "support_calibration":"1"}
        manifest[product] = identity
        support_image = read_rgb(args.dataset/rows[0][0])
        support_view = net.encode(support_image)
        for i,(name,mask) in enumerate([(rows[0][0],None)]+entries, start=-1):
            role = "support" if i < 0 else assignment[i]
            path = args.output/(product+"_"+str(i)+".safetensors")
            meta = dict(identity, role=role, image=name)
            if path.exists():
                with safe_open(str(path), framework="pt") as fd:
                    if fd.metadata() != meta:
                        raise ValueError("Mismatched cached feature")
                continue
            image = read_rgb(args.dataset/name) if i>=0 else support_image
            view = net.encode(image) if i>=0 else support_view
            data = {"x":view.before.detach().float().cpu().contiguous(),
                    "grid":torch.tensor(view.grid), "label":torch.tensor(int(mask is not None)),
                    "coverage":coverage(image, args.dataset/mask if mask else None, view.grid)}
            if role=="grad":
                scores, grads = zip(*(derivative(net,image,view,product,rev) for rev in (False,True)))
                data.update(margins=torch.stack(scores), gradients=torch.stack(grads))
                data["support_margin"] = support_margin(net,image,view,product,support_image,support_view)
                print("Oriented answer gradients",product,i,flush=True)
            save_file(data,str(path),metadata=meta)
        print("Source product", product, "ready",flush=True)
    out = args.output/"manifest.json"
    if out.exists() and json.loads(out.read_text(encoding="utf-8"))!=manifest:
        raise ValueError("Source version mismatch")
    if not out.exists():
        out.write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","model","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--manifest",type=Path)
    cli.add_argument("--seed",type=int,default=91)
    cli.add_argument("--grad-per-label",type=int,default=4)
    cli.add_argument("--pixels",type=int,default=384*384)
    cli.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    cli.add_argument("--threads",type=int,default=4)
    run(cli.parse_args())
