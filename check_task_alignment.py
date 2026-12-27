"""Offline unit checks for semantic direction, slot order and gate training."""
import torch
from fit_gate import Source, paired_loss
from qwen_language import View
from qwen_source import split
from task_alignment import (TrustGate, amplitude, answer_axes, compare, descriptor, margin_shift,
                            pack_grid, region_axis, shift_groups, standardize, update, write)


def check():
    torch.manual_seed(91)
    torch.set_num_threads(1)
    roles = split(91,4)
    assert [list(roles.values()).count(k) for k in ("grad","train","validate")]==[8,12,20]
    x,ref = torch.randn(48,12), torch.randn(72,12)
    diff = compare(x,ref)
    torch.testing.assert_close(compare(x,ref[torch.randperm(72)]),diff,atol=1e-5,rtol=1e-5)
    assert not compare(x).any()
    field = torch.rand(6,8)
    grid = (1,6,8)
    ph = descriptor(field,grid,4)
    torch.testing.assert_close(ph[:,:-1].mean(-1),pack_grid(field,2))
    slots = torch.arange(len(ph))%4
    assert torch.equal(shift_groups(slots,grid,2),slots)
    y = torch.zeros(48)
    y[4:10] = 1
    ax = region_axis(standardize(x),y,4)
    gate = TrustGate(12,4,5)
    m,a,b = gate(x,ph,diff)
    torch.testing.assert_close(m,gate.prior(ph))
    assert torch.equal(a,torch.ones_like(a)) and not b.any()
    w = amplitude(m,ph)
    torch.testing.assert_close(shift_groups(w,grid,2).sort().values,w.sort().values)
    dx = update(x,w,ax)
    torch.testing.assert_close(dx.norm(dim=-1)/x.norm(dim=-1),w*.05)
    view = View(x,None,grid)
    assert write(view,gate,ax,None,ref) is x
    torch.testing.assert_close(write(view,gate,ax,field,ref),x+dx)
    assert not amplitude(torch.ones_like(w),torch.zeros_like(ph)).any()
    # Orientations have already been converted to yes-minus-no logits.
    g = torch.randn(48,12)
    gradients = torch.stack([g,2*g])
    direction,generic,cos = answer_axes(gradients,y,4)
    assert abs(cos-1)<1e-5 and direction.shape==generic.shape==(4,12)
    torch.testing.assert_close(margin_shift(gradients,dx),(gradients*dx).sum((1,2)))
    kwargs = dict(product="test",index=0,role="grad",diff=diff,desc={"zero":ph,"one":ph},
                  gradients=gradients,margins=torch.zeros(2))
    pos = Source(**kwargs,x=x,gt=y,label=1)
    neg = Source(**kwargs,x=-x,gt=y*0,label=0)
    opt = torch.optim.AdamW(gate.parameters(),lr=.003)
    # The last layer starts at zero. The first reference batch updates its
    # reference columns. Only the next such batch can reach diff.weight.
    for step,mode in enumerate(("zero","one","one")):
        loss = paired_loss(gate,pos,neg,mode,direction,.05,.25,.2)
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(loss) and gate.combine.weight.grad.norm()>0
        if step<2:
            assert gate.diff.weight.grad.norm()==0
        opt.step()
    assert all(p.grad is not None and p.grad.norm()>0 for p in gate.parameters())
    neg.role="validate"
    try:
        paired_loss(gate,pos,neg,"zero",direction,.05,.25,.2)
    except ValueError as exc:
        assert "Validation" in str(exc)
    else:
        raise AssertionError("Validation leakage")
    print("OK: direction, per-slot norm, reference permutation, shifts, source-only fitting")


if __name__=="__main__":
    check()
