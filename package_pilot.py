"""Create a local, anonymized VisA+MMAD pilot, split model inputs from truth.

Do not distribute this generated directory. Retain upstream data licenses.
No model or ML framework is required, just numpy and safetensors.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from safetensors import safe_open

from build_visa import digest, relative


FIELDS = ("zero","one","group")


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write(path, items):
    with path.open("x",encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def hash_order(rows):
    return sha256(json.dumps([r["id"] for r in rows],separators=(",",":")).encode()).hexdigest()


def materialize(parent, name, output, dest):
    path = (parent/relative(name)).resolve(strict=True)
    if parent.resolve() not in path.parents or not path.is_file():
        raise ValueError("Unexpected asset path")
    target = output/dest
    with path.open("rb") as source, target.open("xb") as sink:
        shutil.copyfileobj(source,sink)
    if digest(target)!=digest(path):
        raise ValueError("Copy mismatch")
    return dest


def audit_pack(path):
    views = records(path/"inputs.jsonl")
    gold = {r["id"]:r for r in records(path/"evaluation"/"labels.jsonl")}
    questions = records(path/"questions.jsonl")
    answers = {r["qid"]:r for r in records(path/"evaluation"/"answers.jsonl")}
    if len(views)!=len(gold) or len(questions)!=len(answers):
        raise ValueError("Input and answer counts differ")
    if set(r["id"] for r in views)!=set(gold) or set(q["qid"] for q in questions)!=set(answers):
        raise ValueError("Key mismatch")
    refs = set()
    for row in views:
        if set(row)!={"id","product","image","reference","maps"}:
            raise ValueError("Unexpected field in public sample")
        if any(not (path/row[k]).is_file() for k in ("image","reference","maps")):
            raise ValueError("Missing asset")
        target = gold[row["id"]]
        if target["gt"] != int(target["mask"] is not None) or (
                target["gt"] and not (path/target["mask"]).is_file()):
            raise ValueError("Mask and label mismatch")
        refs.add(row["reference"])
        with np.load(path/row["maps"],allow_pickle=False) as a:
            if len(a.files)!=6:
                raise ValueError("Expected two experts and three conditions")
            for name in a.files:
                if name not in {f"{net}_{mode}" for net in ("dino","rn18") for mode in FIELDS}:
                    raise ValueError("Labels are not allowed in score arrays")
                score = a[name]
                if score.ndim!=2 or score.dtype!=np.float32 or not ((score>=0)&(score<=1)).all():
                    raise ValueError("Invalid score")
    for q in questions:
        if set(q)!={"qid","id","question","options"} or q["id"] not in gold:
            raise ValueError("Unexpected QA input")
        if answers[q["qid"]]["answer"] not in q["options"]:
            raise ValueError("Invalid QA label")
    return {"queries":len(views), "normal_supports":len(refs),
            "image_labels":dict(Counter(r["gt"] for r in gold.values())),
            "question_types":dict(Counter(r["type"] for r in answers.values())),
            "questions":len(questions), "continuous_maps":6*len(views)}


def build(args):
    index = args.index
    meta = json.loads((index/"audit.json").read_text(encoding="utf-8"))
    hashes = json.loads((index/"pilot_hashes.json").read_text(encoding="utf-8"))
    rgb = {r["id"]:r["sha256"] for r in hashes["queries"]}
    refs = {r["product"]:r for r in hashes["support"]}
    if digest(args.mmad)!=meta["annotation_sha256"]:
        raise ValueError("MMAD annotation does not match index")
    ann = json.loads(args.mmad.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for r in records(index/"pilot.jsonl"):
        if r["flags"] or r["id"] not in ann or refs[r["product"]]["reference"]!=r["reference"]:
            raise ValueError("Ambiguous label or unverified support")
        groups[r["product"]].append(r)
    out = args.output
    out.mkdir(exist_ok=False,parents=True)
    for sub in ("rgb","maps","evaluation","evaluation/masks"):
        (out/sub).mkdir()
    views,gold,questions,answers = [],[],[],[]
    for product,rows in sorted(groups.items()):
        support = refs[product]
        normal = materialize(args.images,support["reference"],out,"rgb/r_"+support["sha256"][:20]+".jpg")
        maps = {}
        for encoder,folder in (("dino",args.dino),("rn18",args.rn18)):
            with safe_open(str(folder/(product+".safetensors")),framework="numpy") as f:
                if f.metadata()!={"rows":hash_order(rows),"encoder":encoder}:
                    raise ValueError("Expert/row metadata mismatch")
                if not np.array_equal(f.get_tensor("labels"),[r["gt"] for r in rows]):
                    raise ValueError("Expert index differs from label index")
                for mode in FIELDS:
                    maps[encoder+"_"+mode] = f.get_tensor(mode)
        for i,r in enumerate(rows):
            key = "q_"+rgb[r["id"]][:20]
            image = materialize(args.images,r["image"],out,"rgb/"+key+".jpg")
            mask = materialize(args.images,r["mask"],out,"evaluation/masks/"+key+".png") if r["mask"] else None
            path = "maps/"+key+".npz"
            np.savez_compressed(out/path,**{k:v[i] for k,v in maps.items()})
            views.append(dict(id=key,product=product,image=image,reference=normal,maps=path))
            gold.append(dict(id=key,gt=r["gt"],mask=mask,upstream_id=r["id"],
                             original_image=r["image"],original_reference=r["reference"]))
            for j,q in enumerate(ann[r["id"]]["conversation"]):
                qid = key+"_"+str(j)
                questions.append(dict(qid=qid,id=key,question=q["Question"],options=q["Options"]))
                answers.append(dict(qid=qid,type=q["type"],answer=q["Answer"],original_index=j))
    write(out/"inputs.jsonl",sorted(views,key=lambda r:r["id"]))
    write(out/"questions.jsonl",sorted(questions,key=lambda r:r["qid"]))
    write(out/"evaluation/labels.jsonl",gold)
    write(out/"evaluation/answers.jsonl",answers)
    if (args.images/"LICENSE-DATASET").is_file():
        materialize(args.images,"LICENSE-DATASET",out,"LICENSE-VisA.txt")
    report = audit_pack(out)
    report.update(seed=meta["seed"],visa_split_sha256=meta["split_sha256"],
                  annotation_sha256=meta["annotation_sha256"],pilot_sha256=digest(index/"pilot.jsonl"))
    (out/"counts.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if (Path(__file__).parent/"data_card.md").exists():
        shutil.copyfile(Path(__file__).parent/"data_card.md",out/"README.md")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index","images","dino","rn18","mmad","output"):
        p.add_argument("--"+name,type=Path,required=True)
    build(p.parse_args())
