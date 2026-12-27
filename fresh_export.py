"""Pack newly regenerated fields for a fixed RGB-only evaluation cache.

No heatmaps are imported from a previous run. The original CSV index and RGB
root are used to check exact query order, image bytes and reference identity.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.torch import save_file
import torch

from build_visa import digest,load_pilot
from fresh_index import load_index,local_path,write_json
from fresh_scores import SHOTS,map_name
from package_pilot import records
from visa_experts import fingerprint


def pack(root,images,index,output,expert,gate=None):
    if output.exists() or root.resolve() in output.resolve().parents:
        raise ValueError("Choose a fresh experiment folder outside the dataset")
    items,index_sha = load_index(root)
    views = {r["id"]:r for r in items}
    labels = {r["upstream_id"]:r for r in records(root/"evaluation"/"labels.jsonl")}
    status = root/"heatmaps"/expert
    info = json.loads((status/"complete.json").read_text(encoding="utf8"))
    sha = json.loads((status/"sha256.json").read_text(encoding="utf8"))
    if (info["photo_index_sha256"]!=index_sha or info["encoder"]!=expert or
            info["sha256_manifest"]!=digest(status/"sha256.json")):
        raise ValueError("Wrong dataset or expert")
    q = info["quantiles"].copy()
    if gate:
        cfg = json.loads((gate/"summary.json").read_text(encoding="utf8"))["settings"]
        if cfg["expert"]!=expert:
            raise ValueError("Mismatched source expert")
        for mode in SHOTS:
            if not np.allclose(q[mode],cfg["levels"][mode],rtol=1e-5,atol=1e-7):
                raise ValueError("Recalibration mismatch")
        # Legacy evaluator compares the entire source settings dictionary.
        # Its extra group quantile is recorded but there are no group maps.
        q = cfg["levels"]
    groups = load_pilot(index)
    output.mkdir(parents=True,exist_ok=False)
    for product,rows in groups.items():
        values = {stem+mode:[] for mode in SHOTS for stem in ("","raw_","neighbors_")}
        for r in rows:
            label = labels[r["id"]]
            key = label["id"]
            row = views[key]
            if label["original_reference"]!=r["reference"] or label["original_image"]!=r["image"]:
                raise ValueError("Changed reference or query path")
            if row["product"]!=product or label["gt"]!=r["gt"] or label["original_mask"]!=r["mask"]:
                raise ValueError("Product, label or mask differs")
            for field in ("image","reference"):
                if digest(local_path(images,r[field]))!=info["dataset_photos"][row[field]]:
                    raise ValueError("Photograph differs from the source of the fresh map")
            for mode in SHOTS:
                name = map_name(expert,mode,key)
                path = local_path(root,name)
                if digest(path)!=sha[name]:
                    raise ValueError("Changed map")
                with np.load(path,allow_pickle=False) as data:
                    values[mode].append(torch.from_numpy(data["score"]))
                    values["raw_"+mode].append(torch.from_numpy(data["raw"]))
                    values["neighbors_"+mode].append(torch.from_numpy(data["neighbors"]))
        save_file({k:torch.stack(v) for k,v in values.items()},str(output/(product+".safetensors")),
                  metadata=dict(encoder=expert,rows=fingerprint(rows)))
    write_json(output/"summary.json",dict(encoder=expert,source_calibration=q,actual_quantiles=info["quantiles"],
               shots=list(SHOTS),photo_index=index_sha,generation=digest(status/"complete.json"),
               neighbors="top3_raster",grid=info["grid"],weights=info["weights"],
               protocol_index=digest(index),count=sum(map(len,groups.values()))))
    print("Exported",expert,len(groups),"groups without any labels in model inputs")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","images","index","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--gate",type=Path)
    p.add_argument("--expert",choices=["dino","qwen35","rn18","texture","siglip"],required=True)
    a = p.parse_args()
    pack(a.root,a.images,a.index,a.output,a.expert,a.gate)
