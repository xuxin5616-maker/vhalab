"""Build a new VisA benchmark from the raw 1cls split and optional MMAD.

This stage accepts photos and metadata only. Masks and answers go to the
evaluation tree. No legacy predictions or features are accepted as inputs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from build_visa import collect, digest, relative
from check_visa_files import read
from package_pilot import records, write


def local_path(root, name):
    p = (root/relative(name)).resolve(strict=True)
    if root.resolve() not in p.parents or not p.is_file():
        raise ValueError("Not a file in the selected directory")
    return p


def write_json(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)


def duplicate_file(source, output):
    with source.open("rb") as src, output.open("xb") as dst:
        shutil.copyfileobj(src,dst)
    fingerprint = digest(source)
    if fingerprint != digest(output):
        raise ValueError("Non-identical copy")
    return fingerprint


def validate_mask(p, size):
    with Image.open(p) as m:
        if m.size!=size or m.getexif().get(274,1)!=1:
            raise ValueError("Incorrect mask geometry")
        a = np.array(m)
    fg = np.any(a[...,:3]!=0,axis=-1) if a.ndim==3 else a!=0
    if not 0 < fg.sum() < fg.size:
        raise ValueError("Empty or full anomaly mask")
    return int(fg.sum())


def plan(split, mm, seed):
    parts, meta = collect(split,mm,seed=seed)
    extra, _ = collect(split,mm,seed=seed,offset=8)
    a = {r["id"] for r in parts["pilot"]}
    b = {r["id"] for r in extra["pilot"]}
    if a & b or len(a)!=192 or len(b)!=192 or meta["test"]!=2162 or meta["train_normal"]!=8659:
        raise ValueError("Expected the complete official VisA 1cls split")
    gold = {}
    for r in parts["queries"]:
        cohort = "pilot" if r["id"] in a else ("replication" if r["id"] in b else "remaining")
        gold[r["id"]] = cohort
    return parts, meta, gold


def prepare(split, mm, images, output, seed=91):
    output = output.resolve()
    images = images.resolve()
    if output.exists() or images in output.parents or output in images.parents:
        raise ValueError("Use a fresh directory separate from the original data")
    parts, meta, cohorts = plan(split,mm,seed)
    pinned = images/"files.json"
    file_record = None
    if pinned.is_file():
        pinned = json.loads(pinned.read_text(encoding="utf8"))
        if pinned["split_sha256"]!=meta["split_sha256"] or pinned["annotation_sha256"]!=meta["annotation_sha256"]:
            raise ValueError("Unexpected raw data version")
        file_record = pinned["files"]
    questions = json.loads(mm.read_text(encoding="utf-8-sig")) if mm else {}
    output.mkdir(exist_ok=False,parents=True)
    evaluation = output/"evaluation"
    for name in ["rgb","evaluation","evaluation/masks","provenance"]:
        (output/name).mkdir()
    rgb_ids, files, supports = {}, {}, {}
    index, labels, qa, answers, blocked = [], [], [], [], []

    def copy(name,dest):
        if dest in files:
            raise ValueError("Duplicate destination")
        files[dest] = duplicate_file(local_path(images,name),output/dest)
        if file_record is not None and files[dest]!=file_record[name]:
            raise ValueError("Pinned image changed")

    def image(name,prefix):
        h, wh = read(images,name)
        key = prefix+"_"+h[:24]
        if h in rgb_ids or key in rgb_ids.values():
            raise ValueError("Duplicate decoded content or truncated digest")
        rgb_ids[h] = key
        dest = "rgb/"+key+".jpg"
        copy(name,dest)
        return key, dest, wh, h

    for r in parts["support"]:
        if r["gt"] or not r["id"].startswith("VisA/"+r["product"]+"/train/good/"):
            raise ValueError("Only use training normals for 1-shot")
        _, ref, _, rgb_hash = image(r["image"],"r")
        supports[r["product"]] = dict(path=ref,original=r["image"],upstream_id=r["id"],rgb_sha256=rgb_hash)
    for r in parts["queries"]:
        support = supports[r["product"]]
        if support["original"]!=r["reference"] or bool(r["gt"])!=bool(r["mask"]):
            raise ValueError("Reference, label or mask mismatch")
        key, dest, wh, rh = image(r["image"],"q")
        sample = dict(id=key,product=r["product"],image=dest,reference=support["path"],size_wh=list(wh))
        index.append(sample)
        mask, pixels = None, 0
        if r["mask"]:
            mask = "evaluation/masks/"+key+".png"
            copy(r["mask"],mask)
            pixels = validate_mask(output/mask,wh)
        reason = r["flags"] or ([] if r["has_mmad"] else ["no_mmad"])
        labels.append(dict(id=key,gt=r["gt"],mask=mask,foreground_pixels=pixels,
                           upstream_id=r["id"],original_image=r["image"],original_mask=r["mask"],
                           original_reference=r["reference"],cohort=cohorts[r["id"]],rgb_sha256=rh,
                           excluded_qa=reason))
        if reason:
            blocked.append(dict(id=key,upstream_id=r["id"],reason=reason))
        else:
            for j,q in enumerate(questions[r["id"]]["conversation"]):
                qid = key+"_"+str(j)
                qa.append(dict(qid=qid,id=key,question=q["Question"],options=q["Options"]))
                answers.append(dict(qid=qid,type=q["type"],answer=q["Answer"],original_index=j))
        if len(index)%200==0:
            print("Read",len(index),"photos from original data",flush=True)
    if (images/"LICENSE-DATASET").is_file():
        copy("LICENSE-DATASET","LICENSE-VisA.txt")
    # Sort by hash-derived IDs, never by label or anomaly directory.
    write(output/"photos.jsonl",sorted(index,key=lambda x:x["id"]))
    write(output/"questions.jsonl",sorted(qa,key=lambda x:x["qid"]))
    write(evaluation/"labels.jsonl",sorted(labels,key=lambda x:x["id"]))
    write(evaluation/"answers.jsonl",sorted(answers,key=lambda x:x["qid"]))
    write(evaluation/"qa_exclusions.jsonl",blocked)
    write_json(evaluation/"supports.json",supports)
    meta.update(queries=len(index),references=len(supports),unique_decoded_rgb=len(rgb_ids),
                masks=sum(bool(r["mask"]) for r in labels),qa_pairs=len(qa),qa_omitted=len(blocked),
                cohort_sizes=dict(Counter(r["cohort"] for r in labels)),seed=seed,
                rgb_order_sha256=digest(output/"photos.jsonl"),
                qa_types=dict(Counter(r["type"] for r in answers)))
    for name in ["photos.jsonl","questions.jsonl","evaluation/labels.jsonl","evaluation/answers.jsonl",
                 "evaluation/supports.json","evaluation/qa_exclusions.jsonl"]:
        files[name] = digest(output/name)
    write_json(output/"provenance"/"files.json",files)
    write_json(output/"index_complete.json",meta)
    print({key:meta[key] for key in ["queries","references","masks","qa_pairs","qa_omitted","cohort_sizes"]},flush=True)


def load_index(root):
    meta = json.loads((root/"index_complete.json").read_text(encoding="utf8"))
    inputs = root/"photos.jsonl"
    if digest(inputs)!=meta["rgb_order_sha256"]:
        raise ValueError("Photo index changed")
    samples = records(inputs)
    ids = set()
    refs = {}
    for row in samples:
        if set(row)!={"id","product","image","reference","size_wh"}:
            raise ValueError("Unexpected fields in model inputs")
        q, r, product = row["id"],row["reference"],row["product"]
        if q in ids or not q.startswith("q_") or row["image"]!="rgb/"+q+".jpg":
            raise ValueError("Invalid query ID")
        if not r.startswith("rgb/r_") or refs.setdefault(product,r)!=r:
            raise ValueError("Expected one reference per product")
        if not product or not product.isascii() or not product.replace("_","").isalnum():
            raise ValueError("Invalid product name")
        ids.add(q)
    if len(ids)!=meta["queries"] or len(set(refs.values()))!=meta["references"]:
        raise ValueError("Incomplete index")
    return samples,meta["rgb_order_sha256"]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("split","images","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--mmad",type=Path)
    cli.add_argument("--seed",type=int,default=91)
    a = cli.parse_args()
    prepare(a.split,a.mmad,a.images,a.output,a.seed)
