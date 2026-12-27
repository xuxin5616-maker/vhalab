"""Build an offline, keyboard-accessible reader. Raw RGB and float maps stay unchanged."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np
from PIL import Image

from package_pilot import audit_pack, records


def foreground(mask, wh):
    if not mask:
        return [],0.
    with Image.open(mask) as im:
        if im.size!=wh:
            raise ValueError("Ground truth must match image geometry")
        a = np.array(im)
    y = (a[...,:3]!=0).any(-1) if a.ndim==3 else a!=0
    ends = np.flatnonzero(np.diff(y.reshape(-1).astype(np.int8),prepend=0,append=0))
    if ends.size%2 or int(np.diff(ends.reshape(-1,2),axis=1).sum())!=int(y.sum()):
        raise ValueError("Lossless GT run encoding failed")
    return ends.tolist(), float(y.mean())


def panel(m):
    if m.ndim!=2 or not np.all((m>=0)&(m<=1)):
        raise ValueError("Expected a normalized, two-dimensional score map")
    v = np.rint(255*m).astype("uint8")
    k = (m.size+99)//100
    return dict(h=m.shape[0],w=m.shape[1],pixels=b64encode(v.tobytes()).decode("ascii"),
                top=float(np.sort(m.ravel())[-k:].mean()),peak=float(m.max()))


def read_fields(folder,labels):
    if not folder:
        return {}
    by_image = {r["upstream_id"]:{} for r in labels.values()}
    frames = json.loads((folder/"field_order.json").read_text(encoding="utf-8"))
    with np.load(folder/"field_scores.npz",allow_pickle=False) as data:
        for row in frames:
            fields = by_image[row["id"]]
            for method,key in row["fields"].items():
                dest = row["mode"]+"_"+method
                if dest in fields or tuple(row["grid"][1:])!=data[key].shape:
                    raise ValueError("Invalid grid or repeated intervention")
                fields[dest] = panel(data[key])
    expected = {k+"_"+v for k in ("zero","one") for v in ("prior","joint","rank")}
    if not by_image or any(set(fields)!=expected for fields in by_image.values()):
        raise ValueError("Missing intervention maps")
    return by_image


def build(root,name,qa_runs=(),fields_dir=None):
    if Path(name).name!=name or not name.endswith(".html"):
        raise ValueError("Expected one local HTML filename")
    expected = audit_pack(root)
    labels = {r["id"]:r for r in records(root/"evaluation"/"labels.jsonl")}
    extra = read_fields(fields_dir,labels)
    qa = {}
    for folder in qa_runs:
        entries = records(folder/"predictions.jsonl")
        if len(entries)!=json.loads((folder/"complete.json").read_text(encoding="utf-8"))["records"]:
            raise ValueError("Incomplete QA run")
        for r in entries:
            if r["task"]=="v0":
                key = r["id"]
                item = dict(method=r["method"],shots=r["shots"],margin=r["margin"],
                            choice=r["choice"],valid=bool(r["top1"]),correct=r["correct"])
                answers = qa.setdefault(key,{})
                index = (r["shots"],r["method"])
                if index in answers and answers[index]!=item:
                    raise ValueError("Conflicting predictions for one method and prompt")
                answers[index] = item
    cards = []
    for row in records(root/"inputs.jsonl"):
        gt = labels[row["id"]]
        with Image.open(root/row["image"]) as im:
            wh = im.size
        runs,area = foreground(root/gt["mask"] if gt["gt"] else None,wh)
        with np.load(root/row["maps"],allow_pickle=False) as m:
            fields = {k:panel(m[k]) for k in m.files}
        fields.update(extra.get(gt["upstream_id"],{}))
        qa_row = qa.get(gt["upstream_id"],{})
        if qa_runs and not qa_row:
            raise ValueError("Missing V0 data for this query")
        cards.append(dict(id=row["id"],name=gt["upstream_id"],product=row["product"],
                          image=row["image"],ref=row["reference"],gt=gt["gt"],wh=wh,area=area,
                          runs=runs,fields=fields,answers=[qa_row[k] for k in sorted(qa_row)]))
    if len(cards)!=expected["queries"]:
        raise ValueError("Missing queries")
    data = json.dumps(cards,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    html = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    if html.count("<!--DATA-->")!=1:
        raise ValueError("Missing data block")
    with (root/name).open("x",encoding="utf-8") as f:
        f.write(html.replace("<!--DATA-->",data))
    print("Verified and wrote",len(cards),"queries,",sum(len(v["answers"]) for v in cards),"V0 predictions")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",default="expert_review.html")
    p.add_argument("--qa",nargs="+",type=Path,default=[])
    p.add_argument("--fields",type=Path,help="Native gate maps from evaluate_budget --fields")
    args = p.parse_args()
    build(args.root,args.name,args.qa,args.fields)
