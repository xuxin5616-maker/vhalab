"""Hard-alarm pairing and equal-query weighting on tiny manufactured examples."""
import torch

from conditional_cues import aggregate,brackets,measure,win
from match_alignment import local_cues


def test():
    torch.set_num_threads(1)
    # Queries 0 and 1 contain 2 and 1 true sites. Columns after 2 must be
    # excluded for having no matching bracket, nonzero overlap, or cold scores.
    score = torch.tensor([[1.,1.,3.,1.,1.,.1,-1.],
                          [3.,3.,1.,3.,3.,4., 3.],
                          [.875,.75,1.25,1.,.9,0.,1.],
                          [1.25,1.125,.875,1.1,1.1,.2, 2.],
                          [.5, .74, 2.,.5,.5, .7, .5]])
    truth = torch.zeros_like(score)
    truth[0,(0,1,3,4,5,6)] = .01
    truth[1,2] = .5
    truth[2,4] = .00001
    cases,summary = brackets(score,truth)
    assert cases.tolist()==[[0,2,3,0],[0,2,3,1],[1,3,2,2]] and summary["images"]==2
    assert win(score,cases)==.5 and win(torch.ones_like(score),cases)==.5
    v = torch.zeros_like(score)
    v[0,:2] = 1.
    v[1,2] = -1.
    assert win(v,cases)==.5  # equal queries, not 2/3
    bank = {"one.maps.prior":score,"one.local.aligned":truth,"one.local.wrong":-truth,
            "one.local.cosine":v,"one.local.spread":v,"one.local.coordinate":score}
    d = measure(bank,list(range(5)),truth,"one")
    no = measure(bank,[0,1],truth[:2],"one")
    total = aggregate({"x":d,"y":no})
    assert total["products"]==1 and total["counts"]["triplets"]==3
    assert total["paired"]["aligned-teacher"]["mean"]==.5
    assert total["paired"]["aligned-wrong"]["mean"]==1
    assert aggregate({"y":no})["products"]==0
    x = torch.eye(3).expand(3,3,3)
    r = local_cues(x,x*.5,x.roll(1,1),x)
    for k,w in (("cosine",0.),("spread",.5),("aligned",.5),("wrong",1.),("coordinate",0.)):
        torch.testing.assert_close(r[k],torch.full((3,),w))
    print("OK: matched-site bracketing, score balance, visibility, equal image weights and empty strata")


if __name__=="__main__":
    test()
