"""Independent fixtures for the within-product representation diagnostic."""
import numpy as np
import torch

from defect_types import (METHODS, audit_splits, centered_pool, compare_types, dominant_type,
                          match_rows, representations)
from task_alignment import TrustGate


def check():
    torch.manual_seed(55)
    torch.set_num_threads(1)
    p = torch.arange(12).float()*.25
    weights = centered_pool(p)
    torch.testing.assert_close(weights,torch.softmax(2*p,0).view(3,4).sum(1)-1/3)
    assert abs(float(weights.sum()))<1e-6
    assert not centered_pool(torch.zeros(16)).any()
    def typed(n,other=False,purity=1.):
        return {"key":n,"other":other,"purity":purity}
    valid = [typed(1),typed(1),typed(2)]
    ids,items,counts = match_rows(valid+[typed(3,True),None],
                        [typed(1),typed(2),typed(3),typed(2,purity=.85),None],.9)
    assert ids==[0,1,2] and counts==dict(gallery=3,queries=3,usable=2,comparisons=4)
    v = torch.eye(2)
    assert compare_types(v[[0,0,1]],v,ids,items)==[1.,1.]
    assert compare_types(v[[0,0,1]],v.flip(0),ids,items)==[0.,0.]
    assert compare_types(torch.ones(3,2),v,ids,items)==[.5,.5]
    assert not match_rows(valid, [typed(5)],1.)[1]
    vals = np.array([[0,8,8],[0,8,9]],dtype=np.uint8)
    t = dominant_type("pipe_fryum",vals)
    assert t==dict(key=8,purity=.75,other=False,pure=False)
    assert dominant_type("candle",vals[:1])["other"]
    one = {"candle":[{"reference":"train","id":"a"}]}
    try:
        audit_splits(one,one)
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping cohorts accepted")
    x = torch.randn(80,12)
    z = x.reshape(20,48)
    gate = TrustGate(12,4,5)
    axis = torch.randn(4,12)
    # A zero heatmap cannot edit any channel. A zero-initialized trust gate
    # also gives identical original and reranked scores for random inputs.
    for heat in (torch.zeros(8,10),torch.rand(8,10)):
        out = representations(gate,axis,lambda a:a.reshape(20,48),x,z,(1,8,10),heat,None,.05)
        assert set(out)==set(METHODS)
        for k in ("raw","rank"):
            torch.testing.assert_close(out[k],out["rank"])
        torch.testing.assert_close(out["fixed"],out["rank_pool"])
        if not heat.any():
            for k in ("raw","rank","shift","toward","contrast"):
                torch.testing.assert_close(out[k],out["fixed"])
    print("OK: class IDs, disjoint galleries, purity, pair counts, ties and frozen pooling")


if __name__=="__main__":
    check()
