"""No-weights tests for shot prompts, option order, invalid letters, and paired metrics."""
from types import SimpleNamespace
import torch

from conflict_eval import analyze
from qwen_eval import answerable, check_deadline, questions, select, variation_scores
from qa_metrics import aggregate
from qwen_language import triad,Qwen
from option_control import contrast, correct_logp
from order_control import compare as compare_order
from shot_factors import compare as compare_factors


def packed_views():
    net = Qwen.__new__(Qwen)
    net.max_pixels,net.width,net.out,net.pair_native = 384**2,2,8,True
    def merge(x):
        return x.reshape(-1,8)+len(x)
    net.merger = merge
    def vision(pixel_values,image_grid_thw,return_dict):
        assert return_dict
        chunks = (image_grid_thw.prod(-1)//4).tolist()
        return SimpleNamespace(last_hidden_state=pixel_values,pooler_output=merge(pixel_values).split(chunks))
    net.model = SimpleNamespace(model=SimpleNamespace(get_image_features=vision))
    x = torch.arange(40.).reshape(20,2)
    q,r = net.encode_group(x,torch.tensor([[1,2,4],[1,6,2]]))
    assert len(q.before)==8 and len(r.before)==12 and torch.equal(r.before,x[8:])
    assert torch.equal(net.merge_query(q.before,r),q.after)
    assert not torch.equal(net.merge_query(q.before),q.after)
    assert torch.equal(net.merge_query(q.before+1,r),q.after+1)
    assert torch.equal(r.after,merge(x)[2:])


def interventions():
    class Fake:
        letters = {"A":0,"B":1}
        def forward(self,ctx,x):
            return x
        def forward_variants(self,ctx,inputs):
            return torch.stack(inputs)
        def score(self,logits,options):
            return options[logits.argmax().item()]

    ctx = SimpleNamespace(embeddings=torch.zeros(1))
    proposals = {"rgb":None,"joint":torch.tensor([3.,0.]),"shift":torch.tensor([0.,1.])}
    details = {}
    assert variation_scores(Fake(),ctx,proposals,"AB",2,details)=={"joint":"A","shift":"B"}
    assert details["batch_equal_choices"] and details["batch_relative_error"]==0
    broken = Fake()
    broken.forward_variants = lambda context,inputs:torch.stack(inputs[::-1])
    try:
        variation_scores(broken,ctx,proposals,"AB",2,{})
    except ValueError as exc:
        assert "differs" in str(exc)
    else:
        raise AssertionError("Mismatched batch escaped the replay check")
    simple,reverse = [],[]
    for y in (0,1):
        for shots in (0,1):
            for method in ("rgb","joint","shift"):
                record = dict(id=str(y),task="v0",product="a",gt=y,image_grid=[1,8,8],method=method,
                              yes="A",shots=shots,top1="A",choice="A",margin=3+y,correct=bool(y),
                              logits={"A":3+y,"B":0},target="A" if y else "B")
                simple.append(record)
                reverse.append(dict(record,task="reverse",yes="B",margin=-4+y,correct=not y,
                                    target="B" if y else "A"))
    order = compare_order(simple,reverse)
    assert len(order)==6 and all(r["macro"]["same_letter"]==1 for r in order)
    assert all(r["macro"]["sym_accuracy"]==1 and r["macro"]["sym_auc"]==1 for r in order)
    factorial = compare_factors(simple,simple,simple)
    assert factorial["n"]==2 and factorial["methods"]["joint"]["effects"]["add_expert_given_V1"]["mean"]==0
    a = dict(simple[0],logits={"A":1.,"B":2.},correct=True)
    b = dict(a,logits={"A":1001.,"B":1002.})
    assert abs(correct_logp(a)-correct_logp(b))<1e-8
    assert contrast({1:a},{1:simple[0]})["corrected"]==1


def check():
    row = dict(id="abc",product="pcb1",gt=1)
    annotation = {"Question":"Any defect?", "type":"Anomaly Detection",
                  "Options":{"A":"Unknown.", "B":"Yes.", "C":"No.", "D":"Maybe."},"Answer":"B"}
    item = answerable(annotation,0)
    assert item[1:]==("ABCD","B",("B","C"))
    assert "second image" not in item[0]
    assert "second image" in answerable(annotation,1)[0]
    annotation["Answer"]="C"
    assert item[0] == answerable(annotation,0)[0]
    ann = {"abc":{"conversation":[annotation,dict(annotation,type="Defect Description")]}}
    selected = list(questions(row,1,["mmad-desc","mmad-cls"],ann))
    assert len(selected)==1 and selected[0][:2]==("mmad/Defect Description",1)
    logits = list(questions(row,0,["v0","reverse"],{}))
    assert logits[0][4:] == ("A",("A","B")) and logits[1][4:] == ("B",("B","A"))
    assert "second image" in triad("bottle",1) and "first image" in triad("bottle",1)
    assert "glass bottle" in triad("bottle",0) and "marble tile" in triad("tile",0)
    assert select([dict(gt=x) for x in [0,0,1,1]],1) == [0,2]
    records = []
    for method in ("rgb","joint"):
        for i in (0,1):
            pred = "B" if i==0 and method=="joint" else "A"
            records.append(dict(id=str(i),qi=-1,method=method,shots=0,task="v0",product="test",gt=i,
                                correct=pred==("A" if i else "B"),choice=pred,target="A" if i else "B",
                                option_mass=.7,top1=pred if i else None,yes="A",no="B",margin=2*i-1))
    res = {r["method"]:r for r in aggregate(records)}
    assert res["rgb"]["macro"]["choice_accuracy"] == .5
    assert res["joint"]["corrected"]==1 and res["joint"]["harmed"]==0
    assert res["joint"]["macro"]["auc"]==1 and res["joint"]["macro"]["first_accuracy"]==.5
    assert res["joint"]["macro"]["first_valid"]==.5 and res["joint"]["macro"]["choice_accuracy"]==1
    from paired_answers import compare as pairs
    results = pairs([dict(r,image_grid=[1,8,8]) for r in records])
    m = next(r for r in results if r["method"]=="joint")
    assert m["total"]["fp"]==0 and m["total"]["fn"]==0
    assert m["paired"]["rgb"]["prevented_fp"]==1 and m["paired"]["rgb"]["new_fn"]==0
    assert m["paired"]["rgb"]["delta"]["acc"]["mean"]==.5
    for bad_rows in (records+[records[1]],records[1:]):
        try:
            pairs([dict(r,image_grid=[1,8,8]) for r in bad_rows])
        except ValueError:
            pass
        else:
            raise AssertionError("Missing or duplicated prediction accepted")
    from argparse import Namespace
    from cross_domain import plan
    from pathlib import Path
    args = Namespace(output=Path("transfer"),device="cuda",threads=4,pixels=147456,
                     model=Path("vision"),batch_edits=1)
    stages = list(plan(args,Path("dataset"),Path("fit"),Path("images"),Path("split"),Path("qa")))
    assert all(Path(__file__).with_name(s[0]+".py").is_file() for s in stages)
    assert [s[-1] for s in stages if s[0]=="build_visa"]==[0,8]
    assert sum(s[0]=="qwen_eval" for s in stages)==2
    assert all("--download" not in s for s in stages)
    print("OK: independent prompts, order, support, invalid tokens, paired metrics")


if __name__=="__main__":
    idx = list(range(8))
    labels = dict(enumerate([0]*4+[1]*4))
    base = {i:labels[i]^int(i%4>=2) for i in idx}
    expert = {i:labels[i]^(i%2) for i in idx}
    product = {i:"test" for i in idx}
    r = analyze(idx,labels,base,expert,expert,expert,product)
    assert all(v["n"]==2 for v in r["by_group"].values()) and r["accuracy"]==r["macro_auc"]==.5
    assert r["sole_expert_rescues"]==r["sole_rgb_errors"]==2
    r = analyze(idx,labels,base,expert,labels,labels,product)
    assert r["corrected"]==4 and r["harmed"]==0 and r["accuracy"]==r["macro_auc"]==1.
    check_deadline(None)
    check_deadline("2099-02-24T00:30:00+00:00")
    for cutoff,kind in [("2020-01-01T08:00:00+08:00",TimeoutError),("2020-01-01T00:00:00",ValueError)]:
        try:
            check_deadline(cutoff)
        except kind:
            pass
        else:
            raise AssertionError("Unenforced cutoff")
    packed_views()
    check()
    interventions()
