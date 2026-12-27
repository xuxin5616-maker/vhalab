"""Validate rank claims and equal-descriptor examples through the real sampler."""
import numpy as np
import torch
from torch import nn

from alignment import evidence
from heat_rank import example,layout
from registration import register
from semantic import pixels


def verify(a,b,p):
    pair = torch.stack([a,b])
    tiles = pair.reshape(2*p,p)
    old,order = evidence(tiles,torch.ones_like(tiles),p,1)
    old_bool,_ = evidence(tiles,torch.ones_like(tiles,dtype=torch.bool),p,1)
    assert order.tolist()==[0,1]
    torch.testing.assert_close(old[0],old[1],rtol=0,atol=2e-6)
    torch.testing.assert_close(old_bool[0],old_bool[1],rtol=0,atol=2e-6)
    dense = pixels(tiles,torch.ones_like(tiles),p,1)[:,:-1]
    weight = dense[0]-dense[1]
    layer = nn.Linear(p*p,1,bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight[None]/weight.norm())
        z = layer(dense)[:,0]
    torch.testing.assert_close(z[0]-z[1],weight.norm())
    assert weight.abs().max()>.2
    print(p,"pixels, six inputs",old[0].tolist(),"max difference of summaries",
          float((old[0]-old[1]).abs().max()),"linear distinction",float(z[0]-z[1]))


def test():
    torch.set_num_threads(1)
    a,b = layout(32,384,384,14),layout(32,384,384,16)
    assert a["ranks"]=={4:729} and b["ranks"]=={4:576}
    assert a["union_rank"]==49 and b["union_rank"]==16
    assert layout(24,384,384,16)["ranks"]=={1:576}
    # Different phases of a 12-pixel teacher cell inside a 14-pixel patch.
    # The image coordinates are distinct here.
    first = torch.full((32,32),.8)
    second = first.clone()
    first[:,1] = .10
    second[:,2] = .45
    x = register(first,(384,384),(384,384))[0][:14,:14]
    y = register(second,(384,384),(384,384))[0][:14,14:28]
    verify(x,y,14)
    # Same coordinates in a real dynamic grid. Vary only the teacher scores.
    pair = example()
    a,b = pair["canvas"]
    i,j = pair["position"]
    rows,cols = pair["indices"]
    maps = []
    for src,expect in zip(pair["scores"],pair["tiles"]):
        t = torch.zeros(32,32)
        t[np.ix_(rows,cols)] = torch.tensor(src)
        v = register(t,(b,a),(b,a))[0][i*16:i*16+16,j*16:j*16+16]
        torch.testing.assert_close(v.float(),torch.tensor(expect).float())
        maps.append(v)
    verify(*maps,16)
    print("OK: correctly resampled visual fields, known subspaces and ambiguity of six numbers")


if __name__=="__main__":
    test()
