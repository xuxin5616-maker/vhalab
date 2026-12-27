"""Read the eight normal-reference conditions without creating files."""
import sys


def show(owner):
    from a_results import latest,read
    from a_overview import tail,ci,pct
    print("H:score D:difference V:prompt. Joint FP FN Acc AUC source-centered-Acc [%]. Reference effects (pp)")
    for source,sub in [("paths","M"),("visa_paths","AB")]:
        run = latest(owner,source)
        if not run:
            continue
        tail(run)
        for group in sub:
            data = read(run,group+".json")
            if not data:
                continue
            print(group,"Endpoint replay changed choices / max margin difference",
                  sum(v["changed_choices"] for v in data["replay"].values()),
                  max(v["maximum_margin_change"] for v in data["replay"].values()))
            joint = data["methods"]["joint"]
            def show_cell(m,c):
                r = data["methods"][m]["cells"][c]
                return " ".join([m[:1]+c,str(r["fp"]),str(r["fn"]),
                                 *(pct(r["macro"][x]) for x in ("acc","auc","adjusted_acc"))])
            for m,keys in (("rgb",("000",)),("joint",("000","010","100","110")),("shift",("000",))):
                for key in keys:
                    print(group,show_cell(m,key),"|",show_cell(m,key[:2]+"1"))
            for k in "HDV":
                print(group,k,*(name+" "+ci(joint["effects"][k][name]) for name in ("auc","fpr","fnr")))


if __name__=="__main__":
    sys.dont_write_bytecode = True
    from a_overview import owner_path
    show(owner_path())
