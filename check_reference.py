"""Synthetic identification tests for the crossed reference experiment."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from reference_effects import analyze,blocks,summarize
from reference_run import plan
from server_run import ROOT


def arm_routing():
    from unittest.mock import patch
    import torch
    from task_alignment import TrustGate,write
    from reference_paths import ReferencePaths
    from qwen_language import View
    torch.manual_seed(31)
    q,r,b = [View(torch.randn(24,12),None,(1,4,6)) for _ in range(3)]
    z,o = torch.rand(4,6),torch.rand(4,6)
    v = ReferencePaths.__new__(ReferencePaths)
    v.cfg = dict(budget=.05,expert="test")
    v.gate = TrustGate(12,4,4)
    with torch.no_grad():
        v.gate.combine.weight.normal_(0,.2)
    v.axes = dict(task=torch.randn(4,12))
    v.product = None
    v.args = SimpleNamespace(maps=Path("maps"),reuse=Path("base"))
    model = SimpleNamespace(merge_query=lambda x,ref:(x,ref))
    with patch("reference_paths.maps_for",side_effect=[(z[None],"test"),(o[None],"test")]), \
         patch("reference_paths.load_view",return_value=b):
        for ref in (None,r):
            data = dict(v("part",[],0,q,ref,model))
            assert len(data)==8
            for h,d in product((0,1),repeat=2):
                for method in ("joint","shift"):
                    out,normal = data[f"{method}{h}{d}"]
                    assert normal is ref
                    active = b.before if ref is None else r.before
                    expected = write(q,v.gate,v.axes["task"],[z,o][h],active if d else None,shifted=method=="shift")
                    torch.testing.assert_close(out,expected)


def test():
    arm_routing()
    base,full = [],[]
    for group,y,v in product(("left","right"),(0,1),(0,1)):
        def row(name,score):
            k = "AB"[1-y]
            answer = "A" if score>0 else "B"
            return dict(id=group+str(y),product=group,gt=y,shots=v,margin=score,task="v0",
                        method=name,image_grid=[1,2,4],target=k,correct=answer==k,top1=answer,
                        choice=answer,yes="A",no="B",logits={"A":score,"B":0.})
        rgb = 2*y-1+v
        base.append(row("rgb",rgb))
        full.append(row("rgb",rgb))
        for h,d in product((0,1),repeat=2):
            for name in ("joint","shift"):
                r = row(name+str(h)+str(d),2*y-1+3*h+6*d+9*v+2*h*d)
                if h==d==v:
                    base.append(dict(r,method=name))
                full.append(r)
    result = analyze(full,base,{"0_rgb":0.,"1_rgb":1.})
    assert len(result["methods"]["joint"]["cells"])==8
    assert all(d["changed_choices"]==0 for d in result["replay"].values())
    for key,value in zip(["H","D","V","HD","HV","DV","HDV"],[4,7,9,2,0,0,0]):
        assert result["methods"]["joint"]["effects"][key]["bias"]["mean"]==value
    assert result["methods"]["rgb"]["effects"]["H"]["bias"]["mean"]==0
    json.dumps(result,allow_nan=False)
    with redirect_stdout(StringIO()):
        summarize(result)
    for bad in [full[1:],full+[full[0]],[dict(full[0],logits={"A":2.,"B":0.})]+full[1:]]:
        try:
            blocks(bad,base)
        except ValueError:
            pass
        else:
            raise AssertionError("An incomplete or incompatible design was accepted")
    p = Path("mock")
    a = SimpleNamespace(output=p/"out",device="cuda",model=p,pixels=384**2,threads=4)
    stages = list(plan(a,p,[("A",p/"a"),("B",p/"b")],p,p/"mmad.json"))
    assert [s[0] for s in stages]==["preflight","check_all"]+["reference_paths","reference_effects"]*2
    assert all((ROOT/(s[0]+".py")).is_file() and "--download" not in s for s in stages)
    assert len({s[s.index("--output")+1] for s in stages if "--output" in s})==5
    print("OK: eight reference arms, estimands, missing images, replay and two-cohort plan")


if __name__=="__main__":
    test()
