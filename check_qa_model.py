"""Validate full Qwen forward against cached-image replay, with zero and one support."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from qwen_language import Qwen, read_rgb, triad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "images", "index", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pixels", type=int, default=384*384)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--grad", action="store_true", help="Also verify the gradient to query features")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    start = perf_counter()
    model = Qwen(a.model, a.device, a.pixels)
    print("Load in", round(perf_counter()-start, 2), flush=True)
    with a.index.open(encoding="utf-8") as f:
        row = json.loads(next(f))
    images = [read_rgb(a.images/row[k]) for k in ("image", "reference")]
    base = perf_counter()
    views = [model.encode(img) for img in images]
    print("Vision pair", [v.grid for v in views], "in", round(perf_counter()-base, 3), flush=True)
    records = []
    for shots in (0, 1):
        batch = model.inputs(images[:shots+1], triad(row["product"], shots))
        native = model.encode_group(batch.pixel_values,batch.image_grid_thw)
        ctx = model.context(batch,native)
        check = model.reference_check(batch,ctx,native[0],native[1] if shots else None)
        check["single_vs_packed_absmax"] = max(float((x.after.float()-y.after.float()).abs().max())
                                                for x,y in zip(native,views))
        start = perf_counter()
        with torch.no_grad():
            logits = model.forward(ctx)
            parsed = model.score(logits)
            torch.testing.assert_close(model.forward(ctx,native[0].after),logits)
        check.update(shots=shots, seconds_per_pass=(perf_counter()-start)/2,
                     output=parsed, resolution=views[0].grid, tokens=batch.input_ids.shape[1])
        print(check, flush=True)
        if a.grad and shots == 0:
            x = views[0].before.detach().requires_grad_(True)
            answer = model.forward(ctx, model.merger(x))
            grad, = torch.autograd.grad(answer[model.letters["A"]]-answer[model.letters["B"]], x)
            assert 0 < grad.norm() < float("inf") and not any(p.grad is not None for p in model.model.parameters())
            check["grad_norm"] = float(grad.norm())
            print("Gradient norm", check["grad_norm"], flush=True)
        records.append(check)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(records, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
