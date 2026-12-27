"""Regenerate per-photo expert maps directly from frozen weights and RGB.

Select one expert per run. No prior predicted maps, masks or annotations are
read by this stage. Distances and matched token indices are kept for alignment.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from build_pilot import PRODUCTS
from build_visa import digest
from fresh_index import load_index, local_path, write_json
from frozen_towers import Tower, rgb
from visa_experts import Extract, calibrate


SHOTS = ("zero","one")
GRID = {"texture":32,"rn18":28,"dino":32,"qwen35":24,"siglip":27}


class QwenTokens:
    """Frozen vision-only retrieval at blocks 9, 18 and 27. No language weights."""
    def __init__(self, weights, device, cache=None):
        self.encoder, self.grid, self.device = "qwen35", 24, device
        self.cache = cache
        self.net = t = Tower("qwen35",weights)
        if t.depth!=27 or t.count!=576 or t.group!=2:
            raise ValueError("Expected Qwen3.5-9B vision weights")
        t.w = {k:v.to(device) for k,v in t.w.items() if not k.startswith("merger.")}
        for key in ("cos","sin","pos","order"):
            setattr(t,key,getattr(t,key).to(device))
        self.unsort = torch.argsort(t.order)

    @torch.no_grad()
    def __call__(self, path):
        states = self.net.prefix(rgb(path).to(self.device),[18,9,0])
        if self.cache is not None and path.parent.name=="rgb":
            from safetensors.torch import save_file
            target = self.cache/(path.stem+".safetensors")
            if target.exists():
                raise FileExistsError("Will not overwrite a visual feature")
            # Keep the native Qwen merge order for future connector experiments.
            # These arrays never enter similarity or heatmap computation.
            half = {f"block{27-k}":states[k][0].cpu().to(torch.float16).contiguous() for k in (18,9,0)}
            if not all(torch.isfinite(t).all() for t in half.values()):
                raise ValueError("Half precision overflow in feature cache")
            save_file(half,str(target),metadata=dict(order="Qwen2x2",sha256=digest(path),side="24"))
        x = [F.normalize(states[k][0,self.unsort].float(),dim=-1) for k in (18,9,0)]
        return F.normalize(torch.cat(x,dim=-1),dim=-1)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def model_hashes(encoder,weights):
    if encoder=="texture":
        return {}
    if not weights:
        raise ValueError("A local model folder is required")
    if encoder=="qwen35":
        # Native online-free fingerprint, limited to the visual tensors read by the tower.
        from safetensors import safe_open
        h = sha256()
        count = 0
        for p in sorted(weights.glob("model*.safetensors")):
            with safe_open(str(p),framework="pt",device="cpu") as t:
                for k in sorted(t.keys()):
                    if k.startswith("model.visual.") and not k.startswith("model.visual.merger."):
                        tensor = t.get_tensor(k)
                        h.update(k.encode())
                        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
                        h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
                        count += 1
        if not count:
            raise ValueError("No visual tensors")
        return {"visual_tensors":h.hexdigest()}
    needed = ["model.safetensors"]+(["config.json"] if encoder in {"dino","siglip"} else [])
    return {k:digest(local_path(weights,k)) for k in needed}


def source_normals(folder, product, manifest=None):
    if manifest:
        all_rows = json.loads(manifest.read_text(encoding="utf8"))
        names = [r["image"] for r in all_rows if r["category"]==product and r["role"] in ("bank","calibration")]
    else:
        paths = sorted(p.relative_to(folder).as_posix() for p in (folder/product/"train"/"good").glob("*.png"))
        names = random.Random("pilot-91/"+product+"/train/good").sample(paths,20)
    if len(set(names))!=20 or any(not name.startswith(product+"/train/good/") for name in names):
        raise ValueError("Calibration expects independent training normals only")
    return names[:17]


def exclusion(side, device):
    if side<6:
        raise ValueError("Too few tokens")
    pos = torch.arange(side*side,device=device)
    xy = torch.stack([pos//side,pos%side],dim=-1)
    return (xy[:,None,:]-xy[None,:,:]).abs().amax(-1)<=2


@torch.no_grad()
def neighbors(query, normal, side, exclude):
    if query.ndim!=2 or query.shape[0]!=side*side or (normal is not None and normal.shape!=query.shape):
        raise ValueError("Input grid mismatch")
    sim = query @ (query if normal is None else normal).T
    if normal is None:
        sim.masked_fill_(exclude,-torch.inf)
    top = sim.topk(3,dim=1)
    raw = (1-top.values.mean(1)).clamp(0,2).reshape(side,side).cpu().float()
    match = top.indices.reshape(side,side,3).cpu().to(torch.int16)
    if not torch.isfinite(raw).all():
        raise ValueError("Non-finite similarity")
    return raw, match


@torch.no_grad()
def fit_scale(expert, source, manifest):
    levels, names, hashes = defaultdict(list),{},{}
    ignore = exclusion(expert.grid,expert.device)
    seen = set()
    for product in PRODUCTS:
        paths = source_normals(source,product,manifest)
        names[product] = paths
        values = defaultdict(list)
        normal = None
        for i,name in enumerate(paths):
            p = local_path(source,name)
            hashes[name] = digest(p)
            if hashes[name] in seen:
                raise ValueError("Repeated source normal")
            seen.add(hashes[name])
            feat = expert(p)
            if i==0:
                normal = feat
                continue
            for k in SHOTS:
                values[k].append(neighbors(feat,normal if k=="one" else None,expert.grid,ignore)[0])
        for k in SHOTS:
            levels[k].append(torch.quantile(torch.stack(values[k]).flatten(),torch.tensor([.5,.99])))
        print("Calibrated",expert.encoder,product,flush=True)
    return {k:torch.stack(v).mean(0) for k,v in levels.items()}, names, hashes


def map_name(encoder,shot,key):
    return f"heatmaps/{encoder}/{shot}/{key}.npz"


def write_map(path,raw,index,levels):
    score = calibrate(raw,levels)
    if not torch.isfinite(score).all():
        raise ValueError("Invalid calibration")
    with path.open("xb") as f:
        np.savez_compressed(f,raw=raw.numpy(),score=score.numpy(),neighbors=index.numpy())
    return digest(path)


@torch.no_grad()
def generate(root,encoder,weights,source,manifest,device,threads,cache=None):
    if threads<1:
        raise ValueError("Expected positive thread count")
    torch.set_num_threads(threads)
    root = root.resolve()
    rows, signature = load_index(root)
    out = root/"heatmaps"/encoder
    if out.exists() or root not in out.resolve().parents or encoder not in GRID:
        raise ValueError("Choose an unused expert folder inside the new dataset")
    start = utc()
    fingerprints = model_hashes(encoder,weights)
    if cache is not None:
        if encoder!="qwen35" or cache.exists() or root.parent not in cache.resolve().parents or root in cache.resolve().parents:
            raise ValueError("Use a new, separate sibling folder for Qwen states")
        cache.mkdir(parents=True,exist_ok=False)
    if encoder=="siglip":
        from siglip_expert import SiglipExpert
        expert = SiglipExpert(weights,device)
    else:
        expert = QwenTokens(weights,device,cache) if encoder=="qwen35" else Extract(encoder,weights,device)
    if expert.grid!=GRID[encoder]:
        raise ValueError("Unexpected expert grid")
    print("Regenerating from photos",encoder,device,len(rows),flush=True)
    levels, names, source_files = fit_scale(expert,source,manifest)
    out.mkdir(parents=True,exist_ok=False)
    for k in SHOTS:
        (out/k).mkdir()
    ignored = exclusion(expert.grid,device)
    groups = defaultdict(list)
    for r in rows:
        groups[r["product"]].append(r)
    created, photos = {},{}
    for product, items in sorted(groups.items()):
        refname = items[0]["reference"]
        refpath = local_path(root,refname)
        photos[refname] = digest(refpath)
        normal = expert(refpath)
        for row in items:
            key = row["id"]
            p = local_path(root,row["image"])
            photos[row["image"]] = digest(p)
            z = expert(p)
            for shot in SHOTS:
                raw, match = neighbors(z,normal if shot=="one" else None,expert.grid,ignored)
                name = map_name(encoder,shot,key)
                created[name] = write_map(root/name,raw,match,levels[shot])
        print(encoder,product,len(items),"queries,",len(created),"maps saved",flush=True)
    if len(created)!=2*len(rows) or model_hashes(encoder,weights)!=fingerprints:
        raise ValueError("Incomplete generation or weight change")
    code = {n:digest(Path(__file__).with_name(n)) for n in
            ("fresh_scores.py","fresh_index.py","build_pilot.py","visa_experts.py","frozen_towers.py")}
    if encoder=="siglip":
        code["siglip_expert.py"] = digest(Path(__file__).with_name("siglip_expert.py"))
    result = dict(encoder=encoder,started=start,finished=utc(),code=code,weights=fingerprints,
                  source_normal_ids=names,source_fingerprints=source_files,dataset_photos=photos,
                  quantiles={k:v.tolist() for k,v in levels.items()},photo_index_sha256=signature,
                  queries=len(rows),shots=list(SHOTS),grid=expert.grid,maps=len(created),device=device,
                  torch=str(torch.__version__),input_wh={"qwen35":384,"siglip":378}.get(encoder,448),
                  shape="rows,cols",transform="full frame bicubic resize, no crop, no padding",
                  distance="1 - mean of top 3 cosine similarities",neighbors="raster index, row * grid + col",
                  zero="query only, exclude Chebyshev radius 2",one="one fixed training normal")
    write_json(out/"sha256.json",created)
    if cache is not None:
        if len(list(cache.glob("*.safetensors")))!=len(photos):
            raise ValueError("Incomplete visual sidecar")
        write_json(cache/"complete.json",dict(photos=len(photos),weights=fingerprints,code=code,order="Qwen2x2",
                    blocks=[9,18,27],storage="float16",photo_index_sha256=signature))
    result["sha256_manifest"] = digest(out/"sha256.json")
    write_json(out/"complete.json",result)
    print(encoder,"verified",len(created),"regenerated score files",flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("root","source"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--encoder",choices=list(GRID),required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--cache",type=Path,help="Optionally save Qwen states separately for alignment tests")
    p.add_argument("--threads",type=int,default=4)
    a = p.parse_args()
    generate(a.root,a.encoder,a.weights,a.source,a.manifest,a.device,a.threads,a.cache)
