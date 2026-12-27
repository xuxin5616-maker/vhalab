"""Synthetic checks of gradient routing, reference isolation and signed edits."""
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

from alignment import evidence
from semantic import pixels
from channel_source import Example,order,prompts
from channel_writer import KINDS,ChannelWriter,region_loss,six_full,standardize
from qwen_language import View
from train_writers import episode
from writer_eval import CONTROLS


class Frozen:
    """Small fixed differentiable decoder for a chain-rule equality test."""
    def __init__(self,width):
        self.letters = {key:i for i,key in enumerate("ABCDEF")}
        self.w = torch.randn(width,6)

    def context(self,batch,views):
        return batch

    def inputs(self,images,question):
        return torch.arange(6).float()*.04

    def forward(self,ctx,q):
        return (q.tanh()@self.w).mean(0)+ctx

    def merge_query(self,x,ref):
        return x+.02*(ref.before.mean(0) if ref is not None else 0.)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(81)
    w = 18
    net = Frozen(w)
    ex = Example("bottle",32,"bottle/test/broken_large/032.png","m","support",1,{},1)
    clean = Example("bottle",3,"bottle/test/good/003.png",None,"support",0,{},None)
    for epoch in range(4):
        [(a,b,c,d)] = list(order([ex,clean],epoch,91))
        assert {(v.label,s) for v,s in [a,b,c,d]}=={(0,0),(0,1),(1,0),(1,1)}
        for sample in [ex,clean]:
            for s in [0,1]:
                q = list(prompts(sample,s,epoch))
                k,title,opts,y = q[0]
                assert ("A. Yes" in title)==(bool(sample.label)!=(y==1))
                assert len(q)==1+sample.label
                for key,prompt,letters,answer in q[1:]:
                    answer_text = ("A large broken part" if key=="category" else "Top right")
                    assert letters[answer]+". "+answer_text in prompt
    q = View(torch.randn(48,w),None,(1,6,8))
    ref = View(torch.randn(32,w),None,(1,8,4))
    heat = torch.rand(23,31)
    gt = torch.zeros(48)
    gt[:5] = 1.
    for patch,group in [(14,1),(16,2)]:
        grid = torch.rand(4*patch,6*patch)
        valid = torch.ones_like(grid,dtype=torch.bool)
        dense = pixels(grid,valid.float(),patch,group)
        torch.testing.assert_close(six_full(dense,patch),evidence(grid,valid,patch,group)[0])
        dense[0,-1] = .8
        try:
            six_full(dense,patch)
        except ValueError:
            pass
        else:
            raise AssertionError("Unknown partial coverage accepted")
    for kind in KINDS:
        writer = ChannelWriter(w,kind,rank=8,patch=4 if kind=="six" else 3)
        parts = writer.prepare(q,heat,ref.before)
        assert writer.apply_view(q,None) is q.before
        assert torch.equal(writer.apply_view(q,heat,ref.before),q.before)
        prepared = ([q,ref],parts,gt)
        obj,stats = episode(net,writer,ex,1,prepared,[],0,91)
        assert stats["decoder_grad"]>0 and stats["maximum"]==0.
        obj.backward()
        via_bridge = writer.up.weight.grad.clone()
        writer.zero_grad()
        # Independently differentiate all real CE terms without splitting the graph.
        delta,local = writer(*parts)
        direct = .2*region_loss(local,gt)
        for k,title,letters,answer in prompts(ex,1,0):
            prediction = net.forward(net.inputs([],title),net.merge_query(q.before+delta,ref))
            direct = direct+(1. if k=="detection" else .5)*F.cross_entropy(
                prediction[:len(letters)][None]/2.,torch.tensor([answer]))
        direct.backward()
        assert writer.up.weight.grad.norm()>0
        torch.testing.assert_close(writer.up.weight.grad,via_bridge)
        with torch.no_grad():
            writer.up.weight.normal_(0,.8)
        before = ref.before.clone()
        delta,_ = writer.change(parts,q.grid)
        assert delta.abs().sum()>0
        assert (delta.mean(-1).abs()<1e-6).all()
        assert ((delta*standardize(q.before)).sum(-1).abs()<1e-5).all()
        assert torch.equal(writer.change(parts,q.grid,"opposite")[0],-delta)
        for mode in CONTROLS:
            d,_ = writer.change(parts,q.grid,mode)
            assert torch.all(d.norm(dim=-1)<=writer.budget*q.before.norm(dim=-1)+1e-6)
        assert (torch.equal(delta,writer.change(parts,q.grid,"neutral")[0]))==(kind=="vision")
        alt,_ = writer.change(parts,q.grid,"appearance_shift")
        torch.testing.assert_close(delta.norm(dim=1),alt.norm(dim=1))
        assert torch.equal(alt,delta)==(kind=="linear")
        assert torch.equal(ref.before,before)
        x,h,diff,shots = parts
        blank = h.clone()
        blank[:,-1] = 0.
        assert not writer(x,blank,diff,shots)[0].count_nonzero()
        try:
            writer(x,h,diff,0)
        except ValueError:
            pass
        else:
            raise AssertionError("A support difference leaked into 0-shot")
        perm = h.clone()
        perm[:,:-1] = perm[:,:-1].flip(-1)
        same = torch.allclose(delta,writer(x,perm,diff,shots)[0],rtol=2e-5,atol=1e-6)
        assert same==(kind in {"pooled","vision"})
    from collections import defaultdict
    from writer_probe import BASE,names,vectors
    writer_set = {k:ChannelWriter(w,k) for k in [*BASE,"six"]}
    x = q.before
    merger = lambda t:t.reshape(-1,4*w)
    for a in writer_set.values():
        with torch.no_grad():
            a.up.weight.normal_(std=.1)
    for reference in (None,ref.before):
        for probe in (torch.full_like(heat,.5),heat):
            stats = defaultdict(list)
            with torch.no_grad():
                bank = vectors(writer_set,stats,merger,x,merger(x),q.grid,probe,reference,.05)
            assert set(bank)==set(names(writer_set))
            for variant in ("joint","shift","appearance_shift"):
                if probe[0,0]==.5:
                    torch.testing.assert_close(bank["change_"+variant],torch.zeros_like(bank["fixed"]))
                else:
                    assert bank["change_"+variant].norm()>0
            if reference is None:
                torch.testing.assert_close(bank["no_diff"],bank["joint"])
    from writer_run import plan
    for kind in ("channels","target"):
        args = Namespace(workspace=Path("workspace"),output=Path("r"),writer=kind,device="cuda",
                         model=Path("weights"),threads=4,pixels=147456,batch_edits=1)
        extra = (None,None,None) if kind=="channels" else (Path("cached"),Path("rgb"),Path("questions"))
        pipeline = list(plan(args,Path("base"),*extra))
        assert all(Path(__file__).with_name(stage[0]+".py").is_file() for stage in pipeline)
        assert [s[0] for s in pipeline].count("train_writers")==int(kind=="channels")
        assert all("--download" not in s for s in pipeline)
    one = ChannelWriter(w,"joint",patch=14,group=1)
    assert torch.equal(one.apply_view(q,heat),q.before)
    print("OK: signed channel edits, source prompts, frozen gradients, identity, caps and ablations")


if __name__=="__main__":
    test()
