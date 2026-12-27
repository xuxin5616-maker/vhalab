"""Compute matched zero- and one-reference teacher maps for source training.

The input JSON supplies only precomputed normal-source constants. Do not
estimate the scale from unlabeled target queries, even for 0-shot inference.
"""
import argparse
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from build_pilot import PRODUCTS, load_rows, signature
from visa_experts import Extract, calibrate, calibration, maps


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    if args.encoder=="siglip":
        from siglip_expert import SiglipExpert
        model = SiglipExpert(args.weights,args.device)
    else:
        model = Extract(args.encoder, args.weights, args.device)
    if args.calibration is None:
        levels = calibration(model, args.dataset, args.manifest)
    else:
        cfg = json.loads(args.calibration.read_text(encoding="utf-8"))
        if cfg["encoder"] != args.encoder:
            raise ValueError("Mismatched expert calibration")
        values = cfg["source_calibration"] if "source_calibration" in cfg else cfg["quantiles"]
        levels = {k:torch.tensor(v) for k,v in values.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    for product in PRODUCTS:
        rows = load_rows(args.dataset, product, args.manifest)
        reference = model(args.dataset/rows[0][0])
        features = torch.stack([model(args.dataset/name) for name, _, role in rows if role=="example"])
        raw = maps(features, reference, model.grid, include_group=False)
        tensors = {k:calibrate(value, levels[k]) for k,value in raw.items()}
        save_file(tensors, str(args.output/(product+".safetensors")),
                  metadata=dict(rows=signature(rows), encoder=args.encoder,
                                reference=rows[0][0], calibration=json.dumps({k:v.tolist() for k,v in levels.items()})))
        print(product, len(features), "source queries", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "dataset", "output"):
        cli.add_argument("--"+arg, required=True, type=Path)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--calibration", type=Path, help="Optional source-only normal quantiles, otherwise recomputed")
    cli.add_argument("--encoder", choices=["dino", "rn18", "texture", "siglip"], default="dino")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(cli.parse_args())
