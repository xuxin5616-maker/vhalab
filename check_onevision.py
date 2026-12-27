"""Coverage, edge, self-match, and sparse projector controls for OneVision."""
import numpy as np
import torch
import torch.nn.functional as F

from budget_control import contrast_step
from match_onevision import (N,SIDE,weights,intersections,redistribute,shift,neighbors,connector,
                             normalized,standardize,summarize)
from score_onevision import coverage


class FakeProjector:
    def __init__(self,dim):
        self.w = torch.randn(dim,dim+2)

    def project_groups(self,x):
        return F.gelu(x@self.w)


def compare_projection(net,dim):
    x,r = torch.randn(N,dim),torch.randn(N,dim)
    q,m = normalized(x),normalized(r)
    prior = torch.randn(N)
    w = torch.softmax(prior,dim=0)-1/N
    fixed = standardize(net.project_groups(x[None])[0])
    small = connector(net,x,fixed,q,m,prior,w)
    amp = (.5*prior.clamp(-4,4)).tanh().clamp_min(0)
    delta = contrast_step(x,q-m,amp)
    wrong = contrast_step(x,q-shift(m),amp)
    errors = []
    for key,batch in zip(("merged","away","toward","misplaced"),(x,x+delta,x-delta,x+wrong)):
        full = w@standardize(net.project_groups(batch[None])[0])
        errors.append(float((small[key]-full).abs().max()))
        torch.testing.assert_close(small[key],full,rtol=3e-5,atol=3e-6)
    print("Maximum absolute sparse-to-dense readout change",max(errors))


def test():
    torch.set_num_threads(1)
    torch.manual_seed(91)
    length = intersections(32)
    assert length.shape==(27,32) and torch.all(length.sum(1)==14)
    assert torch.all(length.sum(0)[:-1]==12) and length.sum(0)[-1]==6
    forward,reverse = weights(length),weights(length.T)
    assert torch.allclose(forward.sum(1),torch.ones(27))
    assert torch.allclose(reverse.sum(1),torch.ones(32))
    mask = np.zeros((384,384),dtype="uint8")
    mask[378:,:] = mask[:,378:] = 255
    assert not coverage(mask).any()
    mask[364:378,364:378] = 1
    assert abs(float(coverage(mask).sum())-1)<1e-6
    for shape in [(1000,1500),(173,201)]:
        torch.testing.assert_close(coverage(np.ones(shape,dtype="uint8")),torch.ones(N))
    detector = torch.arange(1024).reshape(32,32)
    links = torch.stack([detector.roll(t,1) for t in (5,6,7)],2)
    image = torch.randn(3,N,14)
    q = normalized(image)
    values = neighbors(q,links,forward,reverse,True)
    # Independently rasterize the visible pixels, excluding all six-pixel strips.
    field = q[0].reshape(SIDE,SIDE,-1).repeat_interleave(14,0).repeat_interleave(14,1)
    det = torch.stack([field[i:i+12,j:j+12].mean((0,1)) for i in range(0,378,12)
                       for j in range(0,378,12)])
    assigned = det[links].mean(2).repeat_interleave(12,0).repeat_interleave(12,1)[:378,:378]
    expected = assigned.reshape(SIDE,14,SIDE,14,-1).mean((1,3)).flatten(0,1)
    torch.testing.assert_close(values[0],expected,rtol=1e-5,atol=1e-6)
    bad = links.clone()
    bad[0,0,0] = 0
    try:
        neighbors(q,bad,forward,reverse,True)
    except ValueError:
        pass
    else:
        raise AssertionError("Self-match")
    net = FakeProjector(14)
    fixed = standardize(net.project_groups(image[-1:])[0])
    vals = summarize(q,None,image[-1],fixed,torch.rand(32,32),links,[.1,.6],net,forward,reverse)
    assert not any("coordinate" in k for k in vals)
    assert vals["local.aligned"].shape==(N,)
    actual = neighbors(q,links,forward,reverse,True)
    torch.testing.assert_close(vals["local.aligned"],1-(q*actual).sum(-1).mean(0))
    assert torch.equal(vals["maps.prior"].sort().values,vals["maps.rank"].sort().values)
    assert torch.equal(vals["maps.prior"].sort().values,vals["maps.rank_shift"].sort().values)
    x = torch.randn(N,12)
    torch.testing.assert_close(redistribute(x,torch.eye(SIDE)),x)
    compare_projection(net,14)
    print("OK: observed overlap, edge strips, support isolation, sparse projection")


if __name__=="__main__":
    test()
