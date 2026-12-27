"""Display training status and aggregate numbers only, from the assigned work area."""
from pathlib import Path
import sys


def display(owner):
    from a_results import latest,status,read
    from a_summary import row,intervals
    for tag in ("channels","target"):
        path = latest(owner,tag)
        if not path:
            continue
        status(path)
        if tag=="channels":
            for key in ("joint","linear","vision","pooled"):
                config = read(path,"writers/"+key+"/training.json")
                if config:
                    print(key,config["settings"]["parameters"],
                          "train CE",*[round(v["detection"],4) for v in config["epochs"]],
                          "peak MiB",config["peak_allocated_mib"])
        for label,root in [(tag,path),("replication",path/"replication")]:
            for key in ("detection","unseen"):
                report = read(root,key+".json")
                if not report:
                    continue
                print(label,key,"shot method N acc AUC symAcc symAUC FP FN")
                for x in report["answers"]:
                    row(key[0],x)
                for x in report["answers"]:
                    if x["method"]=="joint":
                        for ctrl in ("rgb","vision","linear","shift","pooled"):
                            intervals(key[0],x,ctrl)
            for x in read(root,"attributes.json",[]):
                if x["method"]=="joint" and x["baseline"] in {"rgb","vision","shift","linear"}:
                    print(label,x["task"],x["shots"],x["n"],"joint -",x["baseline"],"acc pp",
                          *(round(x["macro"]["accuracy"][k]*100,2) for k in ("mean","low","high")))


if __name__=="__main__":
    sys.dont_write_bytecode = True
    project = Path(__file__).resolve().parent
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"} or project.parent.name!="code":
        raise RuntimeError("Choose this project's Linux Conda interpreter")
    display(project.parent.parent)
