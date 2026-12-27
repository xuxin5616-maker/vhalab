"""Source-only examples for a frozen-model channel adapter.

The four product vocabularies mirror the original MVTec AD subfolders.
Auxiliary choices are constructed here from masks and names, not from MMAD.
"""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import random

import numpy as np
from PIL import Image
from safetensors import safe_open

from build_pilot import PRODUCTS,load_rows,signature
from fresh_index import local_path
from qwen_language import NAMES,triad
from qwen_source import split


NAMES_BY_CLASS = {
    "bottle":{"broken_large":"A large broken part","broken_small":"A small broken part",
              "contamination":"Contamination"},
    "hazelnut":{"crack":"A crack","cut":"A cut","hole":"A hole","print":"A printed mark"},
    "carpet":{"color":"Discoloration","cut":"A cut","hole":"A hole",
              "metal_contamination":"Metal contamination","thread":"A loose thread"},
    "tile":{"crack":"A crack","glue_strip":"A strip of glue","gray_stroke":"A gray stroke",
            "oil":"An oil stain","rough":"A rough surface"},
}
QUADRANTS = ("Top left","Top right","Bottom left","Bottom right")


@dataclass
class Example:
    product: str
    index: int
    image: str
    mask: str
    support: str
    label: int
    scores: dict
    quadrant: int

    def category(self):
        p = PurePosixPath(self.image)
        if p.parts[:2]!=(self.product,"test"):
            raise ValueError("Unknown source class")
        return p.parent.name


def quadrant(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    fg = (a[...,:3]!=0).any(-1) if a.ndim==3 else a!=0
    y,x = np.nonzero(fg)
    if not len(x):
        raise ValueError("Empty source mask")
    return 2*int(y.mean()+.5>=fg.shape[0]/2)+int(x.mean()+.5>=fg.shape[1]/2)


def examples(dataset,maps,manifest=None):
    items,info = [],{}
    for j,product in enumerate(PRODUCTS):
        rows = load_rows(dataset,product,manifest)
        paths = [(name,mask) for name,mask,role in rows if role=="example"]
        if [int(m is not None) for _,m in paths]!=[0]*20+[1]*20:
            raise ValueError("Unexpected source split")
        roles = split(91+j,4)
        support = rows[0][0]
        if not support.startswith(product+"/train/good/"):
            raise ValueError("Expected a training normal")
        with safe_open(str(local_path(maps,product+".safetensors")),framework="pt") as f:
            meta = f.metadata()
            if meta["rows"]!=signature(rows) or meta["reference"]!=support:
                raise ValueError("Source photos or normal support changed")
            expected = dict(expert=meta["encoder"],calibration=json.loads(meta["calibration"]))
            if info and info!=expected:
                raise ValueError("Expert mismatch")
            info = expected
            scores = {mode:f.get_tensor(mode) for mode in ("zero","one")}
        if any(x.ndim!=3 or len(x)!=40 for x in scores.values()):
            raise ValueError("Unexpected source score dimensions")
        for i,(image,mask) in enumerate(paths):
            if roles[i] not in {"grad","train"}:
                continue
            pos = quadrant(local_path(dataset,mask)) if mask else None
            ex = Example(product,i,image,mask,support,int(bool(mask)),{k:x[i] for k,x in scores.items()},pos)
            if (mask and ex.category() not in NAMES_BY_CLASS[product]) or (not mask and ex.category()!="good"):
                raise ValueError("Unexpected source defect label")
            items.append(ex)
    if Counter((x.product,x.label) for x in items)!=Counter({(p,y):10 for p in PRODUCTS for y in [0,1]}):
        raise ValueError("Only the 80 designated source training queries are allowed")
    return items,info


def choices(title,allowed,answer,shots,rng):
    opts = list(allowed)
    if not 2<=len(opts)<=6 or len(set(opts))!=len(opts) or answer not in opts:
        raise ValueError("Invalid source vocabulary")
    rng.shuffle(opts)
    letters = "ABCDEF"[:len(opts)]
    lead = "The second image is an acceptable reference. Answer for the first image.\n" if shots else ""
    q = lead+title+"\n"+"\n".join(k+". "+v for k,v in zip(letters,opts))
    q += "\nAnswer with the option's letter from the given choices directly."
    return q,letters,opts.index(answer)


def prompts(ex,shots,epoch,seed=91):
    if ex.product not in PRODUCTS or shots not in (0,1):
        raise ValueError("Invalid source task")
    # Balance the letter mapping within each epoch and swap it at every repeat.
    rev = bool((epoch+ex.index+shots)%2)
    yield "detection",triad(ex.product,shots,rev),"AB",int(bool(ex.label)==rev)
    if ex.label:
        rng = random.Random(f"{seed}/{ex.product}/{ex.index}/{shots}/{epoch}")
        if (epoch+shots)%2:
            title = "Which type of defect is visible on the "+NAMES[ex.product]+"?"
            names = NAMES_BY_CLASS[ex.product]
            yield "category",*choices(title,names.values(),names[ex.category()],shots,rng)
        else:
            title = "Which quadrant contains the center of the defective area?"
            yield "location",*choices(title,QUADRANTS,QUADRANTS[ex.quadrant],shots,rng)


def order(items,epoch,seed):
    """Each step contains one example of each label under each shot count."""
    rng = random.Random(seed+epoch)
    pools = {}
    for y in (0,1):
        for shots in (0,1):
            p = [(x,shots) for x in items if x.label==y]
            rng.shuffle(p)
            pools[y,shots] = p
    if len({len(v) for v in pools.values()})!=1:
        raise ValueError("Unbalanced source data")
    for group in zip(*pools.values()):
        group = list(group)
        rng.shuffle(group)
        yield group
