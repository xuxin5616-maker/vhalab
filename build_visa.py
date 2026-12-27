"""Create a deduplicated VisA index with optional MMAD question pointers.

Standard-library only. Nothing is downloaded. Join by the official VisA split,
category, label directory and filename, never by the numeric stem alone.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stable(seed, text):
    return sha256((str(seed)+"/"+text).encode("utf-8")).hexdigest()


def relative(value):
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in str(path):
        raise ValueError("Require relative paths")
    return path.as_posix()


def load_pilot(index):
    groups = defaultdict(list)
    with index.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            groups[item["product"]].append(item)
    if not groups:
        raise ValueError("Empty pilot")
    pool = index.parent/"references.jsonl"
    allowed = None
    if pool.is_file():
        with pool.open(encoding="utf-8") as f:
            allowed = {(q["product"],q["image"]) for q in map(json.loads,f)
                       if q["gt"]==0 and "/train/good/" in q["id"]}
    ids = set()
    for category, rows in groups.items():
        if not category or not category.isascii() or not category.replace("_","").isalnum():
            raise ValueError("Invalid product folder")
        for row in rows:
            for name in ("image","reference","mask"):
                path = row.get(name)
                if path and (not path.startswith(category+"/") or ".." in path.split("/") or "\\" in path or ":" in path):
                    raise ValueError("Unexpected file path in the pilot index")
            if allowed is not None and (category,row["reference"]) not in allowed:
                raise ValueError("Reference outside training split")
        refs = {item["reference"] for item in rows}
        if len(refs) != 1 or refs.intersection(r["image"] for r in rows):
            raise ValueError("Expected one independent normal per product")
        if any(r["id"] in ids or r["flags"] for r in rows):
            raise ValueError("Duplicate or flagged query")
        ids.update(r["id"] for r in rows)
    if len(ids) != sum(len(r) for r in groups.values()):
        raise ValueError("Duplicate query")
    return groups


def unique_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key: "+k)
        out[k] = v
    return out


def parse_qa(key, record, y, train):
    # Preserve all question IDs. Resolve letters through each question's own options.
    questions = record["conversation"]
    audit, flags = [], []
    for i, q in enumerate(questions):
        options = q.get("Options", {})
        answer = q.get("Answer")
        rule = None
        if answer not in options:
            flags.append("bad_option_key")
        if q.get("type") == "Anomaly Detection":
            name = str(options.get(answer, "")).strip().lower().rstrip(".")
            rule = {"yes": 1, "no": 0}.get(name)
            if rule is None:
                flags.append("ambiguous_detection")
            elif rule != y:
                flags.append("detection_conflict")
        audit.append({"key": key, "index": i, "type": q["type"], "n_options": len(options),
                      "answer": answer, "detection_gt": rule})
    if sum(q["type"] == "Anomaly Detection" for q in questions) != 1:
        flags.append("detection_count")
    candidates = {}
    for name in ("similar_templates", "random_templates"):
        candidates[name] = []
        for template in record.get(name, []):
            if template not in train or template.split("/")[1] != key.split("/")[1]:
                raise ValueError("MMAD template outside same-product training normals")
            candidates[name].append(train[template]["image"])
    return audit, candidates, sorted(set(flags))


def collect(split_csv, annotation=None, seed=91, per_class=8, offset=0):
    train, tests, paths = {}, {}, set()
    with split_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            product, split, label = row["object"], row["split"], row["label"]
            if split not in ("train", "test") or label not in ("normal", "anomaly"):
                raise ValueError("Unexpected split or label")
            image = relative(row["image"])
            mask = relative(row["mask"]) if row["mask"] else None
            y = int(label == "anomaly")
            if split == "train" and y or bool(mask) != bool(y):
                raise ValueError("This pilot expects normal-only training and masks for anomalies")
            if image in paths or not image.startswith(product+"/") or (mask and not mask.startswith(product+"/")):
                raise ValueError("Duplicate image or cross-category path")
            paths.add(image)
            key = "/".join(["VisA", product, split, "bad" if y else "good", PurePosixPath(image).name])
            if key in train or key in tests:
                raise ValueError("Duplicate canonical image ID")
            target = train if split == "train" else tests
            target[key] = dict(id=key, product=product, image=image, mask=mask, gt=y)

    mm = {}
    if annotation is not None:
        with annotation.open(encoding="utf-8-sig") as f:
            mm = {k: v for k, v in json.load(f, object_pairs_hook=unique_keys).items() if k.startswith("VisA/")}
        unmatched = set(mm).difference(tests)
        if unmatched:
            raise ValueError(f"{len(unmatched)} VisA entries in MMAD failed strict matching")

    products = sorted({x["product"] for x in tests.values()})
    if per_class < 1 or offset < 0:
        raise ValueError("Positive count and nonnegative per-label offset required")
    support = {}
    for product in products:
        pool = [r for r in train.values() if r["product"] == product]
        if not pool:
            raise ValueError("Missing training normals")
        support[product] = min(pool, key=lambda r: stable(seed, "support/"+r["id"]))

    queries, question_index, blocked = [], [], []
    for key, row in sorted(tests.items()):
        refs, flags, audit = {}, [], []
        if key in mm:
            audit, refs, flags = parse_qa(key, mm[key], row["gt"], train)
        if flags:
            blocked.append(dict(id=key, flags=flags))
        question_index.extend(audit)
        row = dict(row, reference=support[row["product"]]["image"], has_mmad=key in mm,
                   qa_count=len(audit), candidates=refs, flags=flags)
        queries.append(row)

    pilot = []
    for product in products:
        for y in (0, 1):
            pool = [r for r in queries if r["product"] == product and r["gt"] == y
                    and not r["flags"] and (not mm or r["has_mmad"])]
            if len(pool) < per_class+offset:
                raise ValueError("Insufficient eligible test images")
            pilot.extend(sorted(pool, key=lambda r: stable(seed, "pilot/"+r["id"]))[offset:offset+per_class])
    pilot.sort(key=lambda r: stable(seed, "order/"+r["id"]))
    report = dict(source="VisA 1cls", seed=seed, split_sha256=digest(split_csv),
                  annotation_sha256=digest(annotation) if annotation else None,
                  train_normal=len(train), test=len(queries), test_normal=sum(1-r["gt"] for r in queries),
                  test_anomaly=sum(r["gt"] for r in queries), categories=products, matched_mmad=len(mm),
                  without_mmad=len(tests)-len(mm), question_counts=dict(Counter(q["type"] for q in question_index)),
                  blocked=blocked, pilot=len(pilot), support_images=len(support), offset=offset,per_class=per_class)
    return {"references": list(train.values()), "queries": queries, "questions": question_index,
            "support": list(support.values()), "pilot": pilot}, report


def build(split_csv, annotation, output, seed=91, per_class=8, offset=0):
    rows, report = collect(split_csv, annotation, seed, per_class, offset)
    output.mkdir(exist_ok=False, parents=True)
    for name, items in rows.items():
        with (output/(name+".jsonl")).open("x", encoding="utf-8") as f:
            for v in items:
                f.write(json.dumps(v, ensure_ascii=False)+"\n")
    with (output/"audit.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--mmad", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--per-class", type=int, default=8)
    p.add_argument("--offset",type=int,default=0,help="Skip the first n eligible test images of each product and label")
    args = p.parse_args()
    build(args.split, args.mmad, args.output, args.seed, args.per_class, args.offset)
