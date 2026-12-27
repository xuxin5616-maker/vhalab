"""Display paired MMAD results without sharing any question, prediction or image."""
import sys


def show(owner):
    from a_results import latest,read
    from a_overview import ci
    print("MMAD: cohort, method, shot, question, N, accuracy effect in pp vs RGB and two controls, corrected / harmed vs RGB")
    for tag,method,controls in (("transfer","match",("wrong","visual")),("target","joint",("shift","linear"))):
        run = latest(owner,tag)
        if not run:
            continue
        print(run.name,method,"vs RGB,",*controls)
        for k,sub in [("A",""),("B","replication/")]:
            records = read(run,sub+"attributes.json",[])
            rows = {(r["shots"],r["task"],r["baseline"]):r for r in records if r["method"]==method}
            for shot,task in sorted({(s,t) for s,t,_ in rows}):
                row = rows[shot,task,"rgb"]
                name = task.split()[-1]
                print(k,method,shot,name,row["n"],
                      *(ci(rows[shot,task,c]["macro"]["accuracy"]) for c in ("rgb",*controls)),
                      row["corrected"],row["harmed"])


if __name__=="__main__":
    sys.dont_write_bytecode = True
    from a_overview import owner_path
    show(owner_path())
