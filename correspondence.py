"""Appearance attention restricted to the detector's reprojected candidates.

The original match matrix T equals B S A. Reweight its positive entries in
target-tower feature space. A scrambled query control uses the exact same T.
No masks, prompts, other query photos, labels or class names enter this path.
"""
import math
import torch


class ReferenceAttention:
    def __init__(self,to_rgb,to_expert,temperature=.07):
        self.n,self.d = to_rgb.shape
        if (to_expert.shape!=(self.d,self.n) or not 0<temperature<=1 or
                to_rgb.device!=to_expert.device or to_rgb.dtype!=to_expert.dtype):
            raise ValueError("Invalid raster transfer")
        for w in (to_rgb,to_expert):
            if not (w>=0).all() or not torch.allclose(w.sum(1),torch.ones_like(w[:,0]),atol=1e-6,rtol=0):
                raise ValueError("Each observed site needs a probability distribution")
        self.a = torch.kron(to_expert.contiguous(),to_expert.contiguous())
        self.b = torch.kron(to_rgb.contiguous(),to_rgb.contiguous()).to_sparse().coalesce()
        self.temp = temperature
        order = torch.arange(self.n**2,device=to_rgb.device).view(self.n,self.n)
        self.permutation = order.roll((self.n//2,self.n//2),(0,1)).flatten()

    def prior(self,links,self_only):
        if links.shape!=(self.d,self.d,3) or links.dtype not in (torch.int16,torch.int32,torch.int64):
            raise ValueError("Expected three raster matches")
        ix = links.reshape(-1,3).long().to(self.a.device)
        if ix.min()<0 or ix.max()>=self.d**2 or not (ix.sort(1).values.diff(dim=1)>0).all():
            raise ValueError("Invalid detector neighbors")
        if self_only:
            k = torch.arange(self.d**2,device=ix.device)[:,None]
            if (torch.maximum((ix//self.d-k//self.d).abs(),(ix%self.d-k%self.d).abs())<=2).any():
                raise ValueError("Missing 0-shot radius exclusion")
        h = self.a.index_select(0,ix[:,0])
        for j in (1,2):
            h.add_(self.a.index_select(0,ix[:,j]))
        prior = torch.sparse.mm(self.b,h.div_(3))
        if (prior<0).any() or not torch.allclose(prior.sum(1),torch.ones_like(prior[:,0]),atol=1e-5,rtol=0):
            raise ValueError("Mass lost in overlap mapping")
        if self_only and torch.count_nonzero(prior.diagonal()):
            raise ValueError("A source token leaked back into its own 0-shot retrieval")
        return prior

    def compute(self,q,r,links,self_only):
        if (q.ndim!=3 or r.shape!=q.shape or q.size(1)!=self.n**2 or not q.size(0)
                or not q.size(-1) or q.dtype!=self.a.dtype or q.device!=self.a.device):
            raise ValueError("Expected normalized RGB grids with shared layer/position/channel order")
        if self_only and not torch.equal(q,r):
            raise ValueError("The no-support bank must come from this query")
        prior = self.prior(links,self_only)
        # The inner product sums the per-layer cosine similarities.
        a,b = [x.transpose(0,1).flatten(1) for x in (q,r)]
        affinity = (a@b.T)/q.size(0)
        if not torch.isfinite(affinity).all() or affinity.abs().max()>1.0001:
            raise ValueError("Use unit-normalized features")
        log_mass = prior.log()  # log(0) is intentionally -infinity
        real = (log_mass+affinity/self.temp).softmax(-1)
        control = (log_mass+affinity[self.permutation]/self.temp).softmax(-1)
        return prior,affinity,real,control

    def cues(self,q,r,links,self_only,w,last,expected):
        prior,affinity,real,control = self.compute(q,r,links,self_only)
        if w.shape!=(self.n**2,) or not torch.allclose(
                1-(prior*affinity).sum(1),expected,atol=6e-6,rtol=1e-5):
            raise ValueError("Direct attention and reference transport disagree")
        local,features = {},{}
        for key,matrix in (("fixed",prior),("attend",real),("decoy",control)):
            local["load_"+key] = 1/matrix.square().sum(1)
            if key=="fixed":
                local["candidates"] = (matrix>0).sum(1).float()
                continue
            # For the control only the query used to choose weights is moved.
            # The reported distances and features use the real visual query.
            local[key] = 1-(matrix*affinity).sum(-1)
            features[str(last)+"."+key] = w@q[-1]-(w@matrix)@r[-1]
        return local,features
