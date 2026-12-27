"""Concise, read-only summaries of the independent visual teacher studies."""
import sys


def display(owner):
    from a_overview import pct,ci,line,tail
    from a_results import latest,read
    print("Acc AUC FP/FN symAUC zero | one. Paired AUROC effects at one shot in pp.")
    for name,tests in [("sigtransfer",["matched","trained"]),("onevision",["matched"])]:
        run = latest(owner,name)
        if not run:
            continue
        tail(run)
        for cohort,sub in (("A",""),("B","replication/")):
            for group in tests:
                prev = sub+group+"/"
                prefix = ("SigQ" if name=="sigtransfer" else "QOV")+cohort
                key,controls = ("match",("wrong","visual")) if group=="matched" else ("joint",("shift","linear"))
                d = read(run,prev+"detection.json")
                if d:
                    if key=="match":
                        line(prefix+"RGB",d,"rgb",None)
                        print(prefix,"expert and late",*[pct(c["macro"][k]) for c in d["controls"]
                                                        for k in ("detector","late")])
                    line(prefix+key,d,key,controls[0])
                    items = {r["method"]:r for r in d["answers"] if r["shots"]==1}
                    print(prefix,key,"1shot",*[k+" "+pct(items[k]["macro"]["auc"]) for k in controls],
                          "vs",controls[1],ci(items[key]["paired"][controls[1]]["delta"]["auc"]))
                results = read(run,prev+"attributes.json",[])
                if results:
                    for shot in (0,1):
                        rows = sorted([v for v in results if v["method"]==key and v["shots"]==shot
                                       and v["baseline"]=="rgb"],key=lambda v:v["task"])
                        if rows:
                            print(prefix,key,shot,"MMAD acc pp vs RGB",
                                  *[r["task"].split()[-1][:5]+ci(r["macro"]["accuracy"]) for r in rows])


if __name__=="__main__":
    sys.dont_write_bytecode = True
    from a_overview import owner_path
    display(owner_path())
