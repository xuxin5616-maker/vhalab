"""Make a local review tool. Browser assets are derived from a verified run.

Each click loads one local JS data file. No server, external assets, CDNs or
network are required. This view reads GT and must never be used as model input.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from build_visa import digest
from fresh_index import local_path
from package_pilot import records


def encode(x):
    return b64encode(np.ascontiguousarray(x).tobytes()).decode("ascii")


def map_data(path):
    with np.load(path,allow_pickle=False) as z:
        s,raw,indices = z["score"],z["raw"],z["neighbors"]
        return [int(s.shape[0]),encode(s.astype("<f4")),encode(raw.astype("<f4")),encode(indices.astype("<i2"))]


def view_data(mask):
    with Image.open(mask) as img:
        a = np.array(img)
    m = (a[...,:3]!=0).any(-1) if a.ndim==3 else a!=0
    ends = np.flatnonzero(np.diff(m.ravel().astype(np.int8),prepend=0,append=0))
    if len(ends)%2 or int(np.diff(ends.reshape(-1,2),axis=1).sum())!=int(m.sum()):
        raise ValueError("Failed to verify the loaded mask")
    return ends.tolist()


def pack(item):
    return (json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            .replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
            .replace("\u2028",r"\u2028").replace("\u2029",r"\u2029"))


def build(root):
    checks = json.loads((root/"checks.json").read_text(encoding="utf8"))
    for k,h in checks["model_manifests"].items():
        if digest(local_path(root,k))!=h:
            raise ValueError("Review requires verified inputs")
    views = [records(root/("inputs_"+str(i)+"shot.jsonl")) for i in (0,1)]
    labels = {q["id"]:q for q in records(root/"evaluation"/"labels.jsonl")}
    answers = {q["qid"]:q for q in records(root/"evaluation"/"answers.jsonl")}
    qa = defaultdict(list)
    for q in records(root/"questions.jsonl"):
        a = answers[q["qid"]]
        qa[q["id"]].append([a["type"],q["question"],q["options"],a["answer"]])
    if any(len(rows)!=len(labels) for rows in views):
        raise ValueError("Incomplete QA or model manifest")
    cards = root/"evaluation"/"review"
    cards.mkdir(exist_ok=False)
    meta = []
    for i,(zero,one) in enumerate(zip(*views)):
        uid = one["id"]
        if uid!=zero["id"] or not re.fullmatch(r"q_[0-9a-f]{24}",uid):
            raise ValueError("Expected anonymous paired photo IDs")
        y = labels[uid]
        data = dict(id=uid,rgb=one["image"],ref=one["reference"],size=one["size_wh"],
                    path=y["original_image"],support=y["original_reference"],qa=qa[uid],
                    omitted=y["excluded_qa"],area=y["foreground_pixels"],
                    gt=view_data(local_path(root,y["mask"])) if y["mask"] else None,
                    maps=[{k:map_data(local_path(root,v)) for k,v in obj["maps"].items()} for obj in [zero,one]])
        meta.append([uid,one["product"],y["gt"],y["cohort"],y["original_image"]])
        with (cards/(uid+".js")).open("x",encoding="utf8") as f:
            f.write("showSample("+pack(data)+");\n")
        if (i+1)%200==0:
            print("Review",i+1,flush=True)
    template = Path(__file__).with_name("fresh_review.html").read_text(encoding="utf8")
    if template.count("__REVIEW__")!=1:
        raise ValueError("Expected one data placeholder")
    initial = dict(rows=meta,nets=list(checks["experts"]),count=checks["heatmaps"],qa=checks["qa_pairs"])
    with (root/"review.html").open("x",encoding="utf8") as f:
        f.write(template.replace("__REVIEW__",pack(initial)))
    print("Generated",len(meta),"local example pages")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    build(p.parse_args().root)
