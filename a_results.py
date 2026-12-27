"""Read an experiment's progress or scores without starting a new job.

Run from this project's own Conda interpreter. This is a one-time read, no
process listing or file writes. Limit reading to the owner's experiment logs.
"""
import json
from pathlib import Path
import re
import sys


def latest(owner,key):
    base = (owner/"data"/"vision_alignment"/"rebuilds" if key in {"rebuild","multi"} else
            owner/"outputs"/"vision_alignment")
    if owner not in base.resolve().parents:
        raise ValueError("Work area only")
    name = ("llava_7b_" if key=="onevision" else "q35_9b_")+key+"_"
    return max((d for d in base.glob(name+"*") if re.fullmatch(name+r"\d{8}_\d{6}",d.name)
                and d.is_dir() and not d.is_symlink()),default=None)


def file(root,name):
    piece = root/name
    if root not in piece.resolve().parents:
        raise ValueError("Unexpected output layout")
    return piece


def read(root,name,missing=None):
    path = file(root,name)
    if not path.is_file():
        return missing
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except json.JSONDecodeError:
        return missing


def numbers(data,fields):
    return " ".join(f"{data[k]:.4f}" if k in data and data[k] is not None else "-" for k in fields)


def status(run):
    if run is None:
        return
    logs = sorted(p.name for p in run.glob("[0-9][0-9]_*.log"))
    env = read(run,"environment.json",{})
    print(run.name,"GPU",env.get("visible_devices"),env.get("name"),"transformers",env.get("transformers"))
    if logs:
        path = file(run,logs[-1])
        with path.open("rb") as s:
            s.seek(max(0,s.seek(0,2)-2048))
            lines = s.read().decode("utf8","replace").splitlines()
        line = next((v.strip() for v in reversed(lines) if v.strip()),"")
        line = "".join(c if c.isprintable() else " " for c in line)
        print(logs[-1],line[-88:])
    if "rebuild" in run.name or "9b_multi_" in run.name:
        catalog = read(run,"dataset/index_complete.json",{})
        if not catalog:
            n = sum(1 for _ in file(run,"dataset/rgb").glob("*.jpg"))
            meta = [p.name for p in file(run,"metadata").glob("*") if p.name in {"1cls.csv","mmad.json"}]
            print("Copied",n,"RGBs, retrieved metadata",meta)
        print("VisA",catalog.get("queries"),"QA",catalog.get("qa_pairs"),
              "audited maps",read(run,"dataset/checks.json",{}).get("heatmaps"))
        for key in ("texture","qwen35","siglip","dino","rn18"):
            item = read(run,"dataset/heatmaps/"+key+"/complete.json")
            if item:
                print(key,item["maps"],item["quantiles"])
        return
    for item in read(run,"forward_check.json",[]):
        print(item["shots"],"shot relay err, grad, single-packed max",
              numbers(item,["relative_logit_error","grad_norm","single_vs_packed_absmax"]))
    train = read(run,"fit/summary.json")
    if train:
        print("Train",train["train"],train["validation"],train["metrics"].get("training_gpu"),
              "objective",*[round(train["losses"][k],5) for k in (0,-1)])
    for e,d in read(run,"budget/report.json",{}).get("experts",{}).items():
        for mode,group in d.items():
            row = group["summary"]
            print(e,mode,"patch AP prior joint rank shift",*[round(row[m]["ap"],5)
                    for m in ("prior","joint","rank","rank_shift")])
    metrics = read(run,"fusion/metrics.json") or read(run,"baseline/metrics.json",[])
    order = {(r["shots"],r["method"]):r["macro"] for r in read(run,"order.json",[])}
    if metrics:
        print("shot method n | Acc AUROC TPR TNR first-valid | corrected harmed | sym-acc sym-AUC")
    for r in sorted(metrics,key=lambda a:(a["shots"],a["method"])):
        if r["task"]!="v0":
            continue
        print(r["shots"],r["method"],r["total"]["n"],
              numbers(r["macro"],["choice_accuracy","auc","tpr","tnr","first_valid"]),
              r.get("corrected","-"),r.get("harmed","-"),
              numbers(order.get((r["shots"],r["method"]),{}),["sym_accuracy","sym_auc"]))


if __name__=="__main__":
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"}:
        raise RuntimeError("Use a project Linux Conda environment")
    project = Path(__file__).resolve().parent
    if project.parent.name!="code":
        raise ValueError("Expected work area/code/project layout")
    for profile in ("rebuild","offline","transfer"):
        status(latest(project.parent.parent,profile))
    ck = project.parent.parent/"data"/"checkpoints"
    if project.parent.parent in ck.resolve().parents:
        print("Local DINO model folders",[p.name for p in ck.iterdir()
              if "dino" in p.name.lower() and p.is_dir() and not p.is_symlink() and p.name.isprintable()][:8])
