"""Display concise paired 9B metrics on this project's completed results."""
from pathlib import Path
import sys


def row(label,x):
    k = x["macro"]
    c = x["total"]
    print(label,x["shots"],x["method"],c["n"],
          *(f"{k[f]*100:5.2f}" if f in k else "-" for f in ("acc","auc","sym_acc","sym_auc")),
          "FP FN",c["fp"],c["fn"])


def intervals(label,x,baseline):
    pair = x["paired"].get(baseline)
    if pair:
        print(label,x["shots"],x["method"],"-",baseline,"pp",
              *(" ".join([metric]+[f"{pair['delta'][metric][k]*100:+.2f}" for k in ("mean","low","high")])
                 for metric in ("auc","acc")))


def main(owner):
    from a_results import latest,read
    base = latest(owner,"offline")
    run = latest(owner,"transfer")
    if base:
        from paired_answers import compare,completed,controls
        items = completed(base/"fusion")+[r for r in completed(base/"reverse") if r["task"]=="reverse"]
        results = compare(items)
        print("MVTec",base.name,"shot method n Acc AUROC symAcc symAUC %")
        for x in results:
            row("M",x)
        for x in results:
            if x["method"]=="joint":
                for ctrl in ["rgb","shift","raw"]:
                    intervals("M",x,ctrl)
        for x in controls(base/"index"/"pilot.jsonl",base/"texture",items):
            print("M",x["shots"],"expert / late AUC",*(round(100*x["macro"][k],2) for k in ("detector","late")))
    if not run:
        return
    print("VisA",run.name)
    for cohort,folder in [("A",run),("B",run/"replication")]:
        for test,method,null in [("matches","match","wrong"),("fusion","joint","shift"),("cross","joint","shift")]:
            result = read(folder,test+"_pairs.json")
            if not result:
                continue
            label = cohort+" "+test
            for x in result["answers"]:
                if x["method"] in {"rgb",method,null,"opposite","visual","raw"}:
                    row(label,x)
            for x in result["answers"]:
                if x["method"]==method:
                    intervals(label,x,"rgb")
                    intervals(label,x,null)
            for x in result["controls"]:
                print(label,x["shots"],"expert / late AUC",*(round(100*x["macro"][k],2) for k in ("detector","late")))
        for item in read(folder,"attributes.json",[]):
            if item["baseline"] in ("rgb","wrong"):
                ci = item["macro"]["accuracy"]
                print(cohort,item["task"],item["shots"],item["n"],"match -",item["baseline"],
                      "pp",*(round(ci[k]*100,2) for k in ("mean","low","high")),
                      "fix hurt",item["corrected"],item["harmed"])


if __name__=="__main__":
    sys.dont_write_bytecode = True
    project = Path(__file__).resolve().parent
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"} or project.parent.name!="code":
        raise RuntimeError("Choose this project's Linux Conda interpreter")
    main(project.parent.parent)
