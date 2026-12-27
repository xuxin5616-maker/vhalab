"""No checkpoint needed. Verify correspondence, geometry, text and dose."""
from pathlib import Path
from types import SimpleNamespace

import torch

from match_onevision import N,SIDE,neighbors,weights,intersections
from ov_decoder import PREFIX,SUFFIX,assemble,text_segments
from ov_eval import METHODS,fetch,proposals,responses
from ov_run import plan
from qwen_language import Qwen
from registration import register
from server_run import ROOT


def test():
    torch.set_num_threads(1)
    torch.manual_seed(156)
    q,r = torch.randn(N,14),torch.randn(N,14)
    i = torch.arange(576)
    links = torch.stack([(i+24*k)%576 for k in (4,9,11)],1).reshape(24,24,3)
    f,g = weights(intersections(24)),weights(intersections(24).T)
    expected = neighbors(r.expand(3,-1,-1),links,f,g,True)[0]
    torch.testing.assert_close(fetch(r,links,f,g,True),expected)
    bad = links.clone()
    bad[0,0,0] = 0
    try:
        fetch(r,bad,f,g,True)
    except ValueError:
        pass
    else:
        raise AssertionError("0-shot source leaked")
    s = torch.rand(24,24)
    # Compare exact area overlap with a second, pixel-by-pixel construction.
    pixels,_ = register(s,(24,24),(384,384))
    expected = pixels[:378,:378].reshape(SIDE,14,SIDE,14).mean((1,3))
    torch.testing.assert_close(f@s@f.T,expected.to(f))
    for ref in (None,r):
        variants = proposals(q,ref,s,links,METHODS)
        unchanged = proposals(q,ref,s*0,links,METHODS)
        assert all(torch.equal(q,x) for x in unchanged.values())
        for name,x in variants.items():
            assert ((x-q).norm(dim=-1)/q.norm(dim=-1)).max()<.050001
        for key in ("visual","wrong","opposite"):
            torch.testing.assert_close((variants["match"]-q).norm(dim=-1),(variants[key]-q).norm(dim=-1),
                                       atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(variants["match"]+variants["opposite"],2*q)
        assert not torch.equal(variants["match"],variants["wrong"])
    assert text_segments("Q",1)==[PREFIX,"\n","\nQ"+SUFFIX]
    assert text_segments("Q",0)==[PREFIX,"\nQ"+SUFFIX]
    texts = [torch.zeros(2,14),torch.ones(1,14),torch.ones(3,14)]
    z = assemble(texts,[q,r])
    assert z.shape==(1,N*2+6,14) and torch.equal(z[0,2:2+N],q)
    assert torch.equal(z[0,3+N:3+2*N],r)

    class Fake:
        letters = {"A":0,"B":1}
        score = Qwen.score
        def verify(self,q,images):
            return dict(images=len(images))
        def text(self,q,shots):
            return texts
        def forward(self,x):
            assert torch.equal(x[0,3+N:3+2*N],r)
            return torch.tensor([[.75,-1.,2.]])

    row = dict(id="sample",product="tile",gt=1)
    seen = {}
    results = list(responses(Fake(),{"rgb":q,"match":q+.1,"support":r},row,1,
                             ["v0","reverse"],None,seen))
    assert len(results)==4 and results[0]["margin"]==-results[2]["margin"]==1.75
    assert results[0]["correct"] and not results[2]["correct"] and results[0]["top1"] is None
    assert seen[1]["images"]==2
    w = Path("work")
    jobs = list(plan(SimpleNamespace(device="cuda",threads=1,output=w/"out"),
                     w/"maps",w/"old",w/"images",w/"qa",w/"model"))
    assert len(jobs)==14 and all((ROOT/(j[0]+".py")).is_file() and "--download" not in j for j in jobs)
    assert jobs[5][0]=="ov_eval" and "--smoke" in jobs[5]
    assert sum(j[0]=="paired_answers" for j in jobs)==sum(j[0]=="option_control" for j in jobs)==2
    print("OK: cross-tower geometric overlap, bounded equal-dose controls, answer polarity, two disjoint cohorts")


if __name__=="__main__":
    test()
