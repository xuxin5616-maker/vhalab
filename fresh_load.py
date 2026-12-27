"""Read a single expert and one shot protocol without opening evaluation data."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from build_visa import digest
from fresh_index import local_path
from package_pilot import records
from registration import onevision, qwen


def read_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


class FreshDataset(Dataset):
    """Image-level model inputs. Each sample is an independent still query.

    DataLoader(..., collate_fn=as_list) preserves original shapes. Crop sizes,
    Qwen image_grid_thw and any-res canvas sizes come from the RGB processor.
    """
    def __init__(self,root,expert="dino",shots=0,verify=True):
        if type(shots) is not int or shots not in (0,1):
            raise ValueError("Choose either 0 or 1 normal support")
        self.root = Path(root).resolve()
        self.expert = expert
        self.shots = shots
        self.mode = ("zero","one")[shots]
        checks = json.loads(local_path(self.root,"checks.json").read_text(encoding="utf8"))
        if not re.fullmatch("[a-z0-9]+",expert) or expert not in checks["experts"]:
            raise ValueError("Choose one regenerated expert")
        self.side = int(checks["experts"][expert]["grid"])
        index = f"inputs_{shots}shot.jsonl"
        source = local_path(self.root,index)
        if digest(source)!=checks["model_manifests"][index]:
            raise ValueError("Model manifest changed")
        self.rows = records(source)
        if len(self.rows)!=checks["queries"] or len({r["id"] for r in self.rows})!=len(self.rows):
            raise ValueError("Incomplete query manifest")
        self.hashes = {}
        if verify:
            status = local_path(self.root,"heatmaps/"+expert+"/complete.json")
            if digest(status)!=checks["experts"][expert]["complete_sha256"]:
                raise ValueError("Unregistered generation")
            info = json.loads(status.read_text(encoding="utf8"))
            names = local_path(self.root,"heatmaps/"+expert+"/sha256.json")
            if digest(names)!=info["sha256_manifest"]:
                raise ValueError("Hash list changed")
            self.hashes.update(info["dataset_photos"])
            self.hashes.update(json.loads(names.read_text(encoding="utf8")))

    def __len__(self):
        return len(self.rows)

    def file(self,name):
        p = local_path(self.root,name)
        if self.hashes and digest(p)!=self.hashes[name]:
            raise ValueError("File digest mismatch")
        return p

    def __getitem__(self,i):
        r = self.rows[i]
        fields = {"id","product","image","size_wh","maps"}
        if self.shots:
            fields.add("reference")
        key = r["id"]
        target = f"heatmaps/{self.expert}/{self.mode}/{key}.npz"
        if (set(r)!=fields or not re.fullmatch("q_[a-f0-9]{24}",key)
                or r["image"]!="rgb/"+key+".jpg" or r["maps"][self.expert]!=target):
            raise ValueError("Unexpected input fields, ID or path")
        query = read_image(self.file(r["image"]))
        if tuple(r["size_wh"])!=query.size:
            raise ValueError("Query size differs from metadata")
        with np.load(self.file(target),allow_pickle=False) as data:
            score,raw,idx = [torch.from_numpy(data[k]) for k in ("score","raw","neighbors")]
        shape = (self.side,self.side)
        if (score.shape!=shape or raw.shape!=shape or idx.shape!=(*shape,3)
                or not ((score>=0)&(score<=1)).all() or not ((raw>=0)&(raw<=2)).all()):
            raise ValueError("Unexpected expert map")
        out = dict(id=key,product=r["product"],image=query,score=score,raw=raw,neighbors=idx.long())
        if self.shots:
            if not re.fullmatch(r"rgb/r_[a-f0-9]{24}\.jpg",r["reference"]):
                raise ValueError("Unrecognized support")
            out["reference"] = read_image(self.file(r["reference"]))
        return out


def as_list(examples):
    return list(examples)


def qwen_patch_inputs(sample,image_grid_thw):
    """Use the first image's (1,h,w), not the reference or a padded batch width."""
    return qwen(sample["score"],sample["image"].size,image_grid_thw,dense=True)


def llava_patch_inputs(sample,canvas_size=None):
    """OneVision only. For AnyRes pass the actual canvas (width,height) in pixels."""
    return onevision(sample["score"],sample["image"].size,canvas_size=canvas_size,dense=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--expert",default="dino")
    cli.add_argument("--shots",type=int,default=0)
    cli.add_argument("--index",type=int,default=0)
    a = cli.parse_args()
    torch.set_num_threads(1)
    ds = FreshDataset(a.root,a.expert,a.shots)
    sample = ds[a.index]
    print("Total",len(ds),"product",sample["product"],"id",sample["id"])
    for k in ("image","reference","score","raw","neighbors"):
        if k in sample:
            x = sample[k]
            print(k,x.size if isinstance(x,Image.Image) else tuple(x.shape))
    print("OneVision base descriptor",tuple(llava_patch_inputs(sample).shape))
