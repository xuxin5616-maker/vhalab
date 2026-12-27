"""Check learned writers with real pack conventions and isolated query updates."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from channel_bridge import Layout,qwen_pass,onevision_pass
from channel_writer import ChannelWriter
from native_review import read_field
from registration import onevision,qwen
from task_alignment import compare


class Merger(nn.Module):
    def forward(self,hidden_states):
        return hidden_states.reshape(-1,64)


def test():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"grid.npz"
        scores = np.array([[.25,.98,1.],[.19,.12,0.]],dtype=np.float32)
        np.savez(path,score=scores,other=np.zeros(1))
        assert torch.equal(read_field(path),torch.from_numpy(scores))
        path = path.with_suffix(".npy")
        np.save(path,scores)
        assert torch.equal(read_field(path),torch.from_numpy(scores))
        for bad in (scores[None],scores.astype(np.uint8),scores*1.01,scores-.1,
                    np.array([[np.nan]]),np.empty((1,0))):
            np.save(path,bad)
            try:
                read_field(path)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid heat field")
    torch.manual_seed(554)
    torch.set_num_threads(1)
    grids = [(1,18,28),(1,20,26)]
    n,m = 18*28,20*26
    x = torch.randn(n+m,16)
    heat = torch.rand(32,32)
    w = ChannelWriter(16)
    proj = Merger()
    before = proj(x)
    with qwen_pass(proj,w,heat,(1040,640),grids) as trace:
        out = proj(hidden_states=x)
        out.square().sum().backward()
    assert w.up.weight.grad.norm()>0 and torch.equal(out,before) and trace.patches==n+m
    with torch.no_grad():
        w.up.weight.normal_(std=.1)
    with qwen_pass(proj,w,heat,(1040,640),grids) as trace:
        result = proj(x)
    assert torch.equal(result,trace.projected) and not torch.equal(result[:n//4],before[:n//4])
    assert torch.equal(result[n//4:],before[n//4:]) and torch.equal(before,proj(x))
    h = qwen(heat,(1040,640),grids[0],dense=True)
    delta,_ = w(x[:n],h,compare(x[:n],x[n:]),1)
    torch.testing.assert_close(result[:n//4],proj(x[:n]+delta))
    with qwen_pass(proj,w,None,(1040,640),grids,valid=torch.ones_like(heat)):
        assert torch.equal(proj(x),before)
    with qwen_pass(proj,w,heat,(1040,640),grids[:1]):
        assert not torch.equal(proj(x[:n]),before[:n//4])
    try:
        with qwen_pass(proj,w,heat,(1040,640),grids):
            proj(x[:n])
    except ValueError:
        pass
    else:
        raise AssertionError("Unobserved support")
    assert torch.equal(before,proj(x))
    # OneVision base and two local tiles, each with a separate normal image.
    layout = Layout((950,160),(768,384))
    ref = Layout((500,120),(768,384))
    x = torch.randn(6,729,16)
    projector = nn.Linear(16,32).requires_grad_(False)
    raw = projector(x)
    a = ChannelWriter(16,patch=14,group=1)
    with torch.no_grad():
        a.up.weight.normal_(std=.1)
    h = onevision(heat,layout.size,canvas_size=layout.canvas,dense=True)
    absent = h[:,:,-1]==0
    assert absent.any() and (~absent).any()
    with onevision_pass(projector,a,heat,layout,ref):
        y = projector(x)
    assert torch.equal(y[3:],raw[3:]) and torch.equal(y[:3][absent],raw[:3][absent])
    assert not torch.equal(y[:3][~absent],raw[:3][~absent])
    y[:3].square().mean().backward()
    assert a.up.weight.grad.norm()>0 and projector.weight.grad is None
    mask = onevision(torch.ones(1,1),ref.size,canvas_size=ref.canvas,dense=True)[:,:,-1]==0
    x[3:][mask] = 100*torch.randn_like(x[3:][mask])
    with onevision_pass(projector,a,heat,layout,ref):
        torch.testing.assert_close(y[:3],projector(x)[:3],atol=0,rtol=0)
    with onevision_pass(projector,a,None,Layout((500,100)),valid=torch.ones_like(heat)):
        torch.testing.assert_close(projector(x[:1]),raw[:1])
    print("OK: real grid order, query-only activation, missing-map identity, separated base and tile supports")


if __name__=="__main__":
    test()
