"""Cross-check sparse matrix transport, fixed-candidate attention and scoring."""
import torch
import torch.nn.functional as F

from correspondence import ReferenceAttention
from fresh_metrics import overlap
from fresh_scores import exclusion,neighbors as matches
from match_alignment import normalized,summarize_view,transport,token_order
from match_onevision import intersections,neighbors,weights,summarize
from score_matches import guidance,mixture,mix_summary


class Project:
    def project_groups(self,x):
        return torch.cat([x,x],-1)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(914)
    detector = F.normalize(torch.randn(1024,20),dim=-1)
    raw,idx = matches(detector,None,32,exclusion(32,"cpu"))
    for g in (24,27):
        n = g*g
        if g==24:
            a,b = overlap(32,g),overlap(g,32)
        else:
            size = intersections(32)
            a,b = weights(size),weights(size.T)
        attention = ReferenceAttention(a,b)
        image = torch.randn(3,n,23)
        q = normalized(image)
        T,C,R,D = attention.compute(q,q,idx,True)
        for p in (T,R,D):
            torch.testing.assert_close(p.sum(1),torch.ones(n))
            assert not p.diag().any() and not p[T==0].any()
        assert not torch.equal(T,R) and not torch.equal(R,D)
        assert torch.all((R*C).sum(1)>=(T*C).sum(1)-1e-6)
        torch.testing.assert_close(R,(T*(C/.07).exp())/(T*(C/.07).exp()).sum(1,keepdim=True))
        if g==24:
            torch.testing.assert_close(T,transport(torch.eye(n),idx))
            local = {}
            maps,reps = summarize_view(image,None,raw,idx,[.1,.4],local=local,attention=attention)
            order = token_order()
        else:
            torch.testing.assert_close(T@q,neighbors(q,idx,a,b,True),atol=2e-6,rtol=1e-5)
            fixed = Project().project_groups(image[-1:])
            output = summarize(q,None,image[-1],fixed[0],raw,idx,[.1,.4],Project(),a,b,attention)
            def part(name):
                return {k[len(name)+1:]:v for k,v in output.items() if k.startswith(name+".")}
            local,maps,reps = [part(k) for k in ("local","maps","reps")]
            order = None
        last = "27" if g==24 else "26"
        torch.testing.assert_close(reps[last+".attend"],reps["position"]@(q[-1]-R@q[-1]),atol=2e-6,rtol=1e-5)
        assert not torch.equal(reps[last+".decoy"],reps[last+".attend"])
        bank = {s+"."+prefix+"."+k:v[None] for kset,prefix in ((local,"local"),(maps,"maps"))
                for k,v in kset.items() for s in ("zero","one")}
        fields = {k:[t if order is None else t[order]] for k,t in maps.items()}
        guidance(fields,bank,[0],"zero",order)
        assert set(fields)=={"prior","rank","rank_shift","attend","decoy"}
        result = mix_summary({"abc":mixture(bank,[0])})
        info = result["one"]["macro"]
        assert 1<=info["load_attend"]["full"]["mean"]<=info["candidates"]["full"]["mean"]
    # The unrestricted two-reference case must allow self-coordinate matches.
    A = ReferenceAttention(torch.eye(3),torch.eye(3))
    k = torch.arange(3).repeat(3,3,1)
    x = F.normalize(torch.randn(2,9,5),dim=-1)
    constant = F.normalize(torch.ones_like(x),dim=-1)
    t,_,r,d = A.compute(x,constant,k,False)
    torch.testing.assert_close(t,r)
    torch.testing.assert_close(t,d)
    try:
        A.compute(x,x,k,True)
    except ValueError:
        pass
    else:
        raise AssertionError("Unexcluded self-match")
    print("OK: exact transfer, same support, null query, no self, equal multisets, reference count")


if __name__=="__main__":
    test()
