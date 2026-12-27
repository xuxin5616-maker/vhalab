"""Independent checks of cross-grid mapping and fixed-distribution edits."""
import torch
import torch.nn.functional as F

from fresh_metrics import overlap,spatial
from fresh_scores import exclusion,neighbors
from match_alignment import (BLOCKS,SIDE,distances,normalized,rank_maps,shift,
                             summarize_view,to_grid,token_order,transport)
from score_matches import score_maps,score_types,type_summary,localization_summary
from matched_qa import retrieve,resample,edits
from task_alignment import pack_grid
from task_alignment import shift_groups


def test():
    torch.set_num_threads(1)
    torch.manual_seed(256)
    for src,dst in [(24,32),(32,24),(24,28),(28,24),(7,7),(7,8)]:
        w = overlap(src,dst)
        assert (w>=0).all()
        torch.testing.assert_close(w.sum(-1),torch.ones(dst))
        torch.testing.assert_close(w.sum(0),torch.ones(src)*(dst/src))
        x = torch.randn(src**2,7)
        expected = torch.kron(w,w) @ x
        torch.testing.assert_close(expected,to_grid(x,dst))
        torch.testing.assert_close(spatial(x[:,0].view(src,src),dst).flatten(),expected[:,0])
    n = SIDE**2
    order = token_order()
    assert torch.equal(order[:8],torch.tensor([0,1,24,25,2,3,26,27]))
    x = torch.randn(n,7)
    torch.testing.assert_close(shift(shift(x)),x)
    torch.testing.assert_close(shift(x)[order],shift_groups(x[order],[1,SIDE,SIDE],2))
    for s in (32,28):
        detector = F.normalize(torch.randn(s**2,17),dim=-1)
        raw,idx = neighbors(detector,None,s,exclusion(s,"cpu"))
        torch.testing.assert_close(transport(torch.ones(n,4),idx),torch.ones(n,4))
        basis = transport(torch.eye(n),idx)
        torch.testing.assert_close(basis.sum(1),torch.ones(n))
        assert basis.diag().max()==0
        torch.testing.assert_close(basis@x,transport(x,idx))
        z = retrieve(x[order],(1,SIDE,SIDE),idx)
        torch.testing.assert_close(z,transport(normalized(x),idx)[order])
    for h,w in [(18,28),(20,26),(22,24),(18,30)]:
        order2 = pack_grid(torch.arange(h*w).view(h,w),2)
        features = torch.randn(h*w,8)
        small = resample(features,(h,w),(28,28))
        torch.testing.assert_close(small,torch.kron(overlap(h,28),overlap(w,28)) @ features)
        grid = (1,h,w)
        r = retrieve(features[order2],grid,idx)
        assert r.shape==features.shape
        rect_ref = torch.randn(20*26,8)
        a,b = (1,20,26), (1,h,w)
        quiet = edits(features,b,torch.full_like(raw,.3),idx,rect_ref,a)
        assert all(torch.equal(v,features) for v in quiet.values())
        changes = edits(features,b,(.6+.4*raw).clamp_max(.99),idx,rect_ref,a,
                        methods=("match","wrong","opposite","visual","shift"))
        torch.testing.assert_close(changes["opposite"]+changes["match"],2*features)
        assert not torch.equal(changes["match"],changes["wrong"])
    try:
        retrieve(torch.randn(12*14,8),(1,12,14),idx)
        raise AssertionError("Insufficient 0-shot exclusion accepted")
    except ValueError:
        pass
    q = torch.randn(len(BLOCKS),n,23)
    r = torch.randn_like(q)
    levels = [.1,.4]
    y = normalized(q)
    torch.testing.assert_close(distances(y,y),torch.zeros(n))
    p = torch.randn(n)
    assert torch.equal(rank_maps(p,torch.zeros_like(p),order)["rank"],p)
    class Project:
        @staticmethod
        def project(x):
            return x.reshape(len(x),-1,4*x.size(-1))
    local = {}
    maps,one = summarize_view(q,r,raw,idx,levels,Project(),local)
    assert set(local)=={"aligned","spread","cosine","coordinate","wrong"}
    torch.testing.assert_close(local["coordinate"],distances(normalized(q),normalized(r)))
    for key,v in summarize_view(q,r,raw,idx,levels,Project())[0].items():
        torch.testing.assert_close(v,maps[key],atol=0,rtol=0)
    _,zero = summarize_view(q,None,raw,idx,levels,Project())
    class Sparse(Project):
        project_groups = staticmethod(Project.project)
    f = Project.project(q[-1,order][None])[0]
    checks = []
    for ref,expected in ((r,one),(None,zero)):
        _,reused = summarize_view(q,ref,raw,idx,levels,Sparse(),fixed=f,verify=checks)
        for k,v in expected.items():
            torch.testing.assert_close(v,reused[k])
    assert len(checks)==2 and all(c["max_abs_normalized"]==0 for c in checks)
    from match_alignment import sparse_groups
    z = torch.zeros_like(q[-1])
    restored = sparse_groups(Sparse(),f,q[-1],z,z,order)
    assert torch.equal(restored,f[None].expand(4,-1,-1))
    z[order[5],1] = .3
    restored = sparse_groups(Sparse(),f,q[-1],z,z,order)
    assert torch.equal(restored[1],Project.project((q[-1]+z)[order][None])[0])
    assert "27.coordinate" in one and "27.coordinate" not in zero
    assert not torch.equal(one["27.residual"],zero["27.residual"])
    for key in ("position","27.fixed","27.uniform","merged"):
        torch.testing.assert_close(one[key],zero[key])
    for key in ("away","toward","misplaced"):
        assert not torch.equal(one[key],one["merged"])
    for key in ("rank","rank_shift"):
        torch.testing.assert_close(maps[key].sort().values,maps["prior"].sort().values)
    bank = {}
    for shot in ("zero","one"):
        for method,vector in maps.items():
            bank[shot+".maps."+method] = torch.stack([vector+k for k in range(4)])
        for method in ("residual","fixed","wrong"):
            bank[shot+".reps.27."+method] = torch.eye(2).repeat(2,1)
    labels = [dict(key=k,purity=1.,other=False) for k in (1,2,1,2)]
    types = score_types(bank,labels,[0,1],[2,3],.9)
    report = type_summary({"product":types})
    assert report["counts"]["usable"]==2
    assert report["one"]["macro"]["27.fixed"]==1
    assert report["one"]["paired"]["27.residual-27.wrong"]["mean"]==0.
    gt = torch.zeros(4,SIDE,SIDE)
    gt[1,8,8] = .2
    result = score_maps(bank,gt,torch.tensor([False,True,False,False]),[0,1,2,3])
    summary = localization_summary({"product":result})
    assert summary["one"]["rank"]["positive"]==1
    assert summary["zero"]["prior"]["alerts"]==summary["zero"]["rank"]["alerts"]
    from expert_control import calibrated,combine,evaluate
    equal = calibrated(torch.full((2,32,32),.2),(.1,.2))
    torch.testing.assert_close(equal,torch.zeros(2,24,24),atol=1e-6,rtol=0)
    torch.testing.assert_close(calibrated(torch.full_like(equal,.1),(.1,.2)),
                               -2*torch.ones_like(equal))
    a = torch.zeros_like(equal)
    a[1,:3,:3] = 1.
    fields,pooled = combine(a,a)
    assert torch.equal(fields["local"],a) and torch.equal(pooled["late"],pooled["local"])
    assert torch.equal(pooled["shift"],pooled["late"]/2)
    trial = evaluate(a,a,torch.tensor([False,True]),a)
    assert trial["patch_ap"]["local"]==1 and trial["patch_ap"]["shift"]<1
    print("OK: exact area transport, zero-shot isolation, grouping, aliases and connector controls")


if __name__=="__main__":
    test()
