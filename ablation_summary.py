"""Compare source-only gate training choices, preserving exact target products."""
import argparse
import json
from pathlib import Path
from statistics import mean,stdev

from analysis_stats import boot
from server_run import ABLATIONS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def result(main,others):
    tables = {"dense":read(main/"report.json")["experts"]}
    for tag,extra in ABLATIONS.items():
        params = read(others/tag/"summary.json")["settings"]
        desired = dict(heat_branch="dense",seed=91,conflict=.2,answer_weight=.25)
        desired.update({k[2:].replace("-","_"):v for k,v in zip(extra[::2],extra[1::2])})
        if any(params[k]!=v for k,v in desired.items()):
            raise ValueError("Wrong ablation "+tag)
        tables[tag] = read(others/tag/"budget"/"report.json")["experts"]
    out = {}
    for encoder,modes in tables["dense"].items():
        for mode,ref in modes.items():
            key = encoder+"_"+mode
            out[key] = {}
            for method in ("rank","bounded","rank_joint","joint"):
                base = {r["product"]:r["methods"] for r in ref["products"]}
                records = {}
                for tag,data in tables.items():
                    entries = {r["product"]:r["methods"] for r in data[encoder][mode]["products"]}
                    if entries.keys()!=base.keys() or any(
                            abs(v["prior"]["ap"]-base[p]["prior"]["ap"])>1e-6 for p,v in entries.items()):
                        raise ValueError("Cohort or priors changed")
                    records[tag] = dict(ap=mean(v[method]["ap"] for v in entries.values()),
                                        vs_dense=boot([entries[p][method]["ap"]-base[p][method]["ap"]
                                                       for p in sorted(base)]))
                seeds = [records[t]["ap"] for t in ("dense","seed173","seed347")]
                out[key][method] = dict(results=records,prior=ref["summary"]["prior"]["ap"],
                                        mean_three_seeds=mean(seeds),sd_three_seeds=stdev(seeds))
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("main","others","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    report = result(a.main,a.others)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    for name,items in report.items():
        print(name,"rank AP",{k:round(v["ap"],5) for k,v in items["rank"]["results"].items()})
