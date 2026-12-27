"""Count available independent heat samples, not interpolated pixel values.

Geometry only. Source cells are piecewise constant, regridded by area. At a
fixed output site the map from teacher samples to patch pixels is separable.
The spatial rank therefore factors into two small one-dimensional ranks.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


def rank(matrix):
    return int(np.linalg.matrix_rank(matrix,tol=1e-9))


def quadrants(p):
    if p<2 or p%2:
        raise ValueError("Use an even patch side")
    return np.eye(2).repeat(p//2,axis=1)/(p//2)


@lru_cache(maxsize=320)
def axis(samples,extent,patch):
    """Exact integer endpoints in units of one divided by samples."""
    if min(samples,extent,patch)<1 or extent<patch:
        raise ValueError("Invalid view")
    i = np.arange(extent//patch*patch)[:,None]
    j = np.arange(samples)[None,:]
    data = np.maximum(0,np.minimum((i+1)*samples,(j+1)*extent)-np.maximum(i*samples,j*extent))/samples
    if not np.allclose(data.sum(1),1):
        raise AssertionError("Expected complete coverage")
    return data.reshape(-1,patch,samples)


def layout(samples,height,width,patch):
    y,x = axis(samples,height,patch),axis(samples,width,patch)
    pool = quadrants(patch)
    def ranks(ops):
        return [(rank(t),rank(pool@t)) for t in ops]
    sites = [(a*c,b*d) for a,b in ranks(y) for c,d in ranks(x)]
    joint = rank(np.hstack(y))*rank(np.hstack(x))
    return dict(samples=samples,shape=[height,width],patch=patch,grid=[len(y),len(x)],
                sites=len(sites),pixels=patch**2,union_rank=joint,
                ranks=dict(sorted(Counter(a for a,_ in sites).items())),
                missing_after_four_means=sum(a>b for a,b in sites),
                missing_even_with_one_peak=sum(a>b+1 for a,b in sites),
                mean_rank=sum(a for a,_ in sites)/len(sites))


def example(samples=32,height=288,width=448,p=16):
    """Different local score patches with all six original statistics equal.

    The two score grids need not be identical on neighboring patches.
    The peak stays exactly at .98 over more than 5 percent of this patch.
    """
    pool = quadrants(p)
    best = None
    for i,a in enumerate(axis(samples,height,p)):
        for j,b in enumerate(axis(samples,width,p)):
            if rank(a)*rank(b)<=5:
                continue
            axes = [np.flatnonzero(v.any(0)) for v in (a,b)]
            y,x = a[:,axes[0]],b[:,axes[1]]
            kr = np.kron(y,x)
            peak = int((kr==1).sum(0).argmax())
            if (kr[:,peak]==1).sum()<np.ceil(.05*p*p):
                continue
            m = np.vstack([np.kron(pool@y,pool@x),np.eye(kr.shape[1])[peak]])
            null = np.linalg.svd(m,full_matrices=True)[2][rank(m):].T
            if not null.shape[1]:
                continue
            direction = null@np.linalg.svd(kr@null,full_matrices=False)[2][0]
            if np.max(np.abs(kr@direction))<1e-6:
                continue
            direction = .35*direction/np.max(np.abs(direction))
            original = np.full(len(direction),.5)
            original[peak] = .98
            direction[peak] = 0
            pair = np.stack([original+direction,original-direction])
            cells = pair.reshape(2,len(axes[0]),len(axes[1]))
            patches = y@cells@x.T
            desc = np.stack([np.r_[(pool@v@pool.T).reshape(-1),.98,1.] for v in patches])
            if not np.allclose(desc[0],desc[1],atol=1e-8,rtol=0):
                raise AssertionError("Unequal evidence")
            diff = patches[0]-patches[1]
            gain = float(np.abs(diff).mean())
            if best is None or best["mae"]<gain:
                best = dict(source=samples,canvas=[height,width],patch=p,position=[i,j],
                            indices=[v.tolist() for v in axes],scores=cells.tolist(),tiles=patches.tolist(),
                            descriptors=desc.tolist(),mae=gain,linf=float(np.abs(diff).max()),
                            linear_separation=float((diff*(diff/np.linalg.norm(diff))).sum()))
    if best is None:
        raise ValueError("No matching example on this particular geometry")
    return best


def native_grids(report):
    """Read grid sizes only from the preexisting RGB baseline."""
    done = json.loads((report/"complete.json").read_text(encoding="utf8"))
    rows = (report/"predictions.jsonl").read_text(encoding="utf8").splitlines()
    if len(rows)!=done["records"]:
        raise ValueError("Incomplete grid survey")
    found = {}
    for raw in rows:
        r = json.loads(raw)
        if r["method"]=="rgb" and r["task"]=="v0" and r["shots"]==0:
            t,h,w = r["image_grid"]
            if t!=1 or min(h,w)<2 or h%2 or w%2 or r["id"] in found:
                raise ValueError("Use unique whole Qwen images")
            found[r["id"]] = (16*h,16*w)
    if len(found)!=done["queries"]:
        raise ValueError("Incomplete RGB baseline")
    return found


def diagnostic(bases=()):
    grids = {}
    for v in bases:
        group = native_grids(v)
        if grids.keys()&group.keys():
            raise ValueError("Duplicate query")
        grids.update(group)
    counts = Counter(grids.values())
    records = {}
    for side in (24,27,28,32):
        result = dict(qwen384=layout(side,384,384,16),onevision384=layout(side,384,384,14))
        if counts:
            items = [dict(count=n,**layout(side,h,w,16)) for (h,w),n in sorted(counts.items())]
            num = sum(d["sites"]*d["count"] for d in items)
            dist = Counter()
            for d in items:
                dist.update({rank:n*d["count"] for rank,n in d["ranks"].items()})
            result["native"] = dict(queries=len(grids),sites=num,ranks=dict(sorted(dist.items())),geometries=items,
                                     avg_rank=sum(k*v for k,v in dist.items())/num,
                                     missing_after_four_means=sum(x["missing_after_four_means"]*x["count"] for x in items),
                                     missing_even_with_one_peak=sum(x["missing_even_with_one_peak"]*x["count"] for x in items))
        records[side] = result
    return dict(model="full frame, area overlap, constant within each teacher cell",
                grids=records,collision=example())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,nargs="*",default=[])
    parser.add_argument("--output",type=Path,required=True)
    a = parser.parse_args()
    data = diagnostic(a.baseline)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    for side,item in data["grids"].items():
        print(side,[(k,v["ranks"]) for k,v in item.items()])
    x = data["collision"]
    print("Synthetic pair",x["position"],x["descriptors"],x["mae"],x["linear_separation"])
