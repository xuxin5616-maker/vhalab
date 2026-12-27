"""Image-independent checks for score budget and appearance controls."""
import torch
from torch.nn import functional as F

from budget_control import centered, contrast_step, corrected, neighbors, reassign
from evaluate_budget import measure, raster
from evaluate_gate import within_image_pairs
from task_alignment import TrustGate, compare, descriptor, pack_grid, standardize


def check():
    torch.manual_seed(91)
    torch.set_num_threads(1)
    x = torch.randn(80,24)
    ref = torch.randn(48,24)
    grid = 1,8,10
    scores = torch.rand(8,10)
    p = pack_grid(scores,2)
    torch.testing.assert_close(raster(p,grid),scores)
    valid = torch.rand(80)>.3
    assert torch.equal(reassign(p,p,valid),p)
    reverse = reassign(p,-p,valid)
    assert torch.equal(reverse[~valid],p[~valid])
    for k in range(4):
        vals = reverse[k::4][valid[k::4]]
        assert torch.equal(vals.sort().values,p[k::4][valid[k::4]].sort().values)
        centered_values = centered(p,valid)[k::4][valid[k::4]]
        assert centered_values.median()==0
    diff = neighbors(x,grid,None)
    torch.testing.assert_close(neighbors(x,grid,ref),compare(x,ref))
    # First query at (0,0) excludes the 3x3 corner. Build the expected value
    # in true raster order independently of the vectorized mask.
    id_map = raster(torch.arange(80),grid)
    allowed = torch.ones((8,10),dtype=torch.bool)
    allowed[:3,:3] = False
    bank = standardize(x[id_map[allowed]])
    z = standardize(x)[0]
    val,idx = F.cosine_similarity(z[None],bank).topk(4)
    expect = z-((val/.07).softmax(0)[:,None]*bank[idx]).sum(0)
    torch.testing.assert_close(diff[0],expect,atol=1e-5,rtol=1e-5)
    delta = contrast_step(x,diff,p)
    torch.testing.assert_close(delta.norm(dim=1)/x.norm(dim=1),.05*p)
    assert (delta*standardize(x)).sum(1).abs().max()<1e-5
    assert not contrast_step(x,torch.ones_like(x),p).any()
    assert not contrast_step(x,standardize(x),p).any()
    assert not contrast_step(x,diff,torch.zeros_like(p)).any()
    gate = TrustGate(24,4,5)
    desc = descriptor(scores,grid,4)
    y = (p>.9).float()
    check_pair = within_image_pairs(gate,x,diff,desc,y)
    assert check_pair["high_win"]==check_pair["low_win"]==check_pair["neutral_win"]==.5
    with torch.no_grad():
        gate.combine.weight.normal_()
    result = corrected(gate,x,desc,diff,grid,distance=diff)
    assert (result["bounded"]-result["prior"]).abs().max()<=.500001
    stats = measure({k:[v,v] for k,v in result.items()},[y,torch.zeros_like(y)],[1,0])
    assert stats["rank"]["alerts"]==stats["prior"]["alerts"]
    assert stats["rank"]["changed_scores"]>0 and stats["rank"]["auc"]==.5
    print("OK: native raster, budgets, matched ties, neighbor exclusion and tangent directions")


if __name__=="__main__":
    check()
