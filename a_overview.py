"""One-screen overview of this project's metrics. Read-only, no file transfers."""
from pathlib import Path
import sys


def tail(folder):
    from a_results import file
    logs = sorted(folder.glob("[0-9][0-9]_*.log"))
    if not logs:
        return
    with file(folder,logs[-1].name).open("rb") as f:
        f.seek(max(0,f.seek(0,2)-2048))
        lines = f.read().decode("utf8","replace").splitlines()
    text = next((v.strip() for v in reversed(lines) if v.strip()),"")
    print(folder.name[7:],logs[-1].stem,"".join(c if c.isprintable() else " " for c in text)[-68:])


def pct(x):
    return f"{100*x:.2f}"


def ci(d):
    return f"{100*d['mean']:+.2f}[{100*d['low']:.2f},{100*d['high']:.2f}]"


def line(prefix,report,kind,control):
    if not report:
        return
    groups = {(r["shots"],r["method"]):r for r in report["answers"]}
    def run(shot):
        item = groups[shot,kind]
        macro,total = item["macro"],item["total"]
        return " ".join([pct(macro["acc"]),pct(macro["auc"]),str(total["fp"])+"/"+str(total["fn"]),
                         pct(macro["sym_auc"])])
    row = [prefix,run(0),"|",run(1)]
    if kind!="rgb":
        effects = groups[1,kind]["paired"]
        row.extend([ci(effects[k]["delta"]["auc"]) for k in ("rgb",control)])
    print(*row)


def summary(owner):
    from a_results import latest,read,file
    table = {k:latest(owner,k) for k in ("channels","transfer","target","paths","visa_paths","multi")}
    for v in table.values():
        if v:
            tail(v)
    if table["multi"]:
        multi = table["multi"]
        check = read(multi,"dataset/checks.json")
        if check:
            print("Audited",check["queries"],check["heatmaps"],check["qa_pairs"],"gallery",
                  file(multi,"dataset/review.html").exists())
            for expert,methods in read(multi,"metrics/report.json",{}).get("summaries",{}).get("remaining",{}).items():
                print(expert,"remaining 0+1 AUC AP",*[pct(methods[k][v]) for k in ("zero","one")
                                                   for v in ("image_auc","patch_ap")])
    print("Acc AUC FP/FN symAUC 0-shot | 1-shot / 1-shot paired AUC vs RGB and spatial control (pp)")
    src = table["channels"]
    if src:
        result = read(src,"detection.json")
        line("M:RGB",result,"rgb",None)
        line("M:vec",result,"joint","shift")
    for label,sub in [("A",""),("B","replication/")]:
        tr = table["transfer"]
        wr = table["target"]
        if tr:
            m = read(tr,sub+"matches_pairs.json")
            line(label+":RGB",m,"rgb",None)
            line(label+":match",m,"match","wrong")
            line(label+":tex",read(tr,sub+"fusion_pairs.json"),"joint","shift")
            line(label+":Qvis",read(tr,sub+"cross_pairs.json"),"joint","shift")
            if m:
                print(label,"Qvis expert, late AUC",*[pct(c["macro"][k]) for c in m["controls"]
                                                      for k in ("detector","late")])
        if wr:
            line(label+":vec",read(wr,sub+"detection.json"),"joint","shift")
            line(label+":unseen",read(wr,sub+"unseen.json"),"joint","shift")
    print("Vector controls 1-shot AUC and difference from joint in pp (joint minus control)")
    for k,name,sub in [("channels","M",""),("target","A",""),("target","B","replication/")]:
        if not table[k]:
            continue
        report = read(table[k],sub+"detection.json")
        if not report:
            continue
        items = {v["method"]:v for v in report["answers"] if v["shots"]==1}
        for group in [("linear","vision","pooled"),("neutral","no_diff","channel_shift")]:
            print(name,*[" ".join([key,pct(items[key]["macro"]["auc"]),
                                  ci(items["joint"]["paired"][key]["delta"]["auc"])]) for key in group])


def owner_path():
    project = Path(__file__).resolve().parent
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"} or project.parent.name!="code":
        raise RuntimeError("Choose this project's Linux Conda interpreter")
    return project.parent.parent


if __name__=="__main__":
    sys.dont_write_bytecode = True
    summary(owner_path())
