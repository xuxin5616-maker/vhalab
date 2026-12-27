"""Train the small trust gate on labeled MVTec source categories only.

Use the frozen visual foreground contrast, or the order-controlled localized
answer-gradient contrast, as fixed directions. Optimize region discrimination,
reliability under matched maps, and optionally a first-order answer loss.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from build_pilot import PRODUCTS
from semantic_pilot import discrimination
from task_alignment import (TrustGate, amplitude, answer_axes, compare, descriptor, margin_shift,
                            region_axis, standardize, unit_rows, update)


@dataclass
class Source:
    product: str
    index: int
    role: str
    x: torch.Tensor
    diff: torch.Tensor
    desc: dict
    gt: torch.Tensor
    label: int
    gradients: torch.Tensor = None
    margins: torch.Tensor = None

    def to(self,device):
        return Source(self.product,self.index,self.role,self.x.to(device),self.diff.to(device),
                      {k:v.to(device) for k,v in self.desc.items()},self.gt.to(device),self.label,
                      None if self.gradients is None else self.gradients.to(device),
                      None if self.margins is None else self.margins.to(device))


def tensors(path):
    with safe_open(str(path),framework="pt") as f:
        return {k:f.get_tensor(k) for k in f.keys()}, f.metadata()


def load_source(root, source_maps):
    meta = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    entries = []
    for p in PRODUCTS:
        scores,sm = tensors(source_maps/(p+".safetensors"))
        normal,nm = tensors(root/(p+"_-1.safetensors"))
        if nm["role"]!="support" or sm["reference"]!=nm["image"] or nm["rows"]!=sm["rows"]:
            raise ValueError("Expert and camera support do not coincide")
        for i in range(40):
            record,m = tensors(root/(p+"_"+str(i)+".safetensors"))
            if any(m[k]!=val for k,val in meta[p].items()) or m["rows"]!=sm["rows"]:
                raise ValueError("Image, expert and feature index mismatch")
            x = record["x"]
            h = {k:descriptor(scores[k][i],record["grid"]) for k in ("zero","one")}
            if any(len(v)!=len(x) for v in h.values()) or (m["role"]=="grad") != ("gradients" in record):
                raise ValueError("Unknown grid or gradient partition")
            item = Source(p,i,m["role"],x,compare(x,normal["x"]),h,record["coverage"],
                          int(record["label"]),record.get("gradients"),record.get("margins"))
            entries.append(item)
        print("Prepared",p,flush=True)
    for k in ("model_config","width","pixels"):
        if len(set(m[k] for m in meta.values()))!=1:
            raise ValueError("Cannot mix source models or resolutions")
    return entries, meta[PRODUCTS[0]], sm


def axes_from_source(train, slots=4):
    bank = defaultdict(lambda:defaultdict(list))
    oriented = []
    for r in train:
        if r.role not in ("grad","train"):
            raise ValueError("Held-out source sample cannot enter anchor construction")
        if r.label:
            d = region_axis(standardize(r.x),r.gt,slots)
            if d is not None:
                bank["visual"][r.product].append(d)
        if r.role=="grad":
            joint,generic,cos = answer_axes(r.gradients,r.gt,slots)
            oriented.append(cos)
            bank["generic"][r.product].append(generic)
            if r.label and joint is not None:
                bank["task"][r.product].append(joint)
    axes,stats = {},{"gradient_order_cosine":mean(oriented),"grad_cases":len(oriented)}
    for key in ("visual","generic","task"):
        values = bank[key]
        if set(values)!=set(r.product for r in train):
            raise ValueError("Missing positive task anchor for a source product")
        axes[key] = unit_rows(torch.stack([torch.stack(v).mean(0) for v in values.values()]).mean(0))
        stats[key+"_images"] = sum(len(v) for v in values.values())
    for a,b in (("task","visual"),("generic","visual"),("task","generic")):
        stats[a+"_"+b+"_cosine"] = float(F.cosine_similarity(axes[a],axes[b]).mean())
    return axes,stats


def observation(gate,r,mode):
    diff = r.diff if mode=="one" else torch.zeros_like(r.x)
    desc = r.desc[mode]
    logit,weight,correction = gate(r.x,desc,diff)
    return logit,diff,desc,weight,correction


def paired_loss(gate,positive,negative,mode,axis,budget,ans_weight,conflict_weight):
    """Sample one defective and one nominal source image from the same product."""
    if (positive.label,negative.label)!=(1,0) or positive.product!=negative.product:
        raise ValueError("Expected a same-product pair")
    if any(r.role not in {"train","grad"} for r in (positive,negative)):
        raise ValueError("Validation data cannot enter training")
    pl,pd,ph,pa,pb = observation(gate,positive,mode)
    nl,nd,nh,na,nb = observation(gate,negative,mode)
    pos = torch.where(positive.gt>=.01)[0]
    if not len(pos):
        raise ValueError("Positive sample without any valid defect patch")
    clean = torch.cat((pl[positive.gt<1e-6],nl))
    hard = gate.prior(nh).topk(max(1,len(nl)//20)).indices
    local = (.5*F.softplus(-pl[pos]).mean()+.25*F.softplus(clean).mean()
             +.25*F.softplus(nl[hard]).mean())
    # Prefer preserving a useful prior if the source data provide no evidence to change it.
    penalty = torch.stack([(pa-1).square().mean(),(na-1).square().mean(),
                           pb.square().mean(),nb.square().mean()]).mean()
    loss = local+.02*penalty
    # Match the random training order even for the ablation without this loss.
    ids = pos[torch.randint(len(pos),(24,)).to(pos.device)]
    bg = hard[torch.randint(len(hard),(24,)).to(hard.device)]
    if conflict_weight:
        # Both sites see exactly the same local map, first high and then low.
        high = nh[bg]
        low = nh[gate.prior(nh).topk(24,largest=False).indices]
        maps = torch.cat([high,low])
        a = gate(positive.x[ids].repeat(2,1),maps,pd[ids].repeat(2,1))[0]
        b = gate(negative.x[bg].repeat(2,1),maps,nd[bg].repeat(2,1))[0]
        loss = loss + conflict_weight*F.softplus(.5-(a-b)).mean()
    # Only zero-reference source questions supplied answer gradients.
    if ans_weight and mode=="zero":
        for row,logit,h in [(positive,pl,ph),(negative,nl,nh)]:
            if row.gradients is not None:
                delta = update(row.x,amplitude(logit,h),axis,budget)
                pred = row.margins+margin_shift(row.gradients,delta)
                loss = loss + .5*ans_weight*F.softplus((1-2*row.label)*pred).mean()
    return loss


@torch.no_grad()
def validation(gate,valid):
    out = {}
    for mode in ("zero","one"):
        for kind in ("prior","joint"):
            per_product = []
            for p in sorted({s.product for s in valid}):
                scores,gt = [],[]
                for row in valid:
                    if row.product==p:
                        raw = gate.prior(row.desc[mode])
                        scores.append(raw if kind=="prior" else observation(gate,row,mode)[0])
                        gt.append(row.gt)
                m,y = torch.cat(scores),torch.cat(gt)
                keep = (y>=.01)|(y<1e-6)
                per_product.append(discrimination(m[keep], y[keep]>=.01)["ap"])
            out[mode+"_"+kind+"_macro_patch_ap"]=mean(per_product)
    return out


def optimize(gate,train,task_axis,epochs=6,budget=.05,answer_weight=.25,conflict=.2):
    if any(r.role not in ("train","grad") for r in train) or (answer_weight and task_axis is None):
        raise ValueError("Use fit examples and a task axis for answer supervision")
    optimizer = torch.optim.AdamW(gate.parameters(),lr=.002,weight_decay=.01)
    losses = []
    for epoch in range(epochs):
        pairs = []
        for product in PRODUCTS:
            for role in ("grad","train"):
                pos = [r for r in train if r.product==product and r.role==role and r.label]
                neg = [r for r in train if r.product==product and r.role==role and not r.label]
                if len(pos)!=len(neg):
                    raise ValueError("Unbalanced source partition")
                for sid,j in enumerate(torch.randperm(len(neg)).tolist()):
                    for mode in ("zero","one"):
                        pairs.append((pos[sid],neg[j],mode))
        values = []
        for idx in torch.randperm(len(pairs)).tolist():
            pos,neg,mode = pairs[idx]
            loss = paired_loss(gate,pos,neg,mode,task_axis,budget,answer_weight,conflict)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            values.append(float(loss.detach()))
        losses.append(mean(values))
        print("Epoch",epoch+1,"mean objective",round(losses[-1],6),flush=True)
    return losses


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.output.exists():
        raise FileExistsError("New run directory required")
    entries,meta,expert = load_source(args.source,args.maps)
    train = [r for r in entries if r.role in ("train","grad")]
    valid = [r for r in entries if r.role=="validate"]
    if len(train)!=80 or len(valid)!=80:
        raise ValueError("Expected two equal disjoint source halves")
    axes,stats = axes_from_source(train)
    device = torch.device(args.device)
    gate = TrustGate(int(meta["width"]),16,heat_branch=args.heat_branch).to(device)
    train = [sample.to(device) for sample in train]
    print("Gate optimizer device",next(gate.parameters()).device,flush=True)
    losses = optimize(gate,train,axes["task"].to(device),args.epochs,args.budget,args.answer_weight,args.conflict)
    stats.update(validation(gate.cpu().eval(),valid))
    stats["training_device"] = str(device)
    if device.type=="cuda":
        stats["training_gpu"] = torch.cuda.get_device_name(device)
        stats["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device)//(1024**2)
    hyper = dict(epochs=args.epochs,budget=args.budget,answer_weight=args.answer_weight,
                 conflict=args.conflict,seed=args.seed,rank=32,patch=16,slots=4,heat_branch=args.heat_branch)
    settings = {"expert":expert["encoder"],"levels":json.loads(expert["calibration"]),
                "model_config":meta["model_config"],"width":int(meta["width"]),
                "pixels":int(meta["pixels"]),**hyper}
    weights = {"gate."+k:v.detach().cpu().contiguous() for k,v in gate.state_dict().items()}
    weights.update({"axis."+k:v.contiguous() for k,v in axes.items()})
    args.output.mkdir(parents=True)
    save_file(weights,str(args.output/"gate.safetensors"),metadata={"settings":json.dumps(settings)})
    report = dict(settings=settings, metrics=stats, losses=losses, train=len(train), validation=len(valid))
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","maps","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu",help="Device used for gate optimization")
    p.add_argument("--seed",type=int,default=91)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--budget",type=float,default=.05)
    p.add_argument("--answer-weight",type=float,default=.25)
    p.add_argument("--conflict",type=float,default=.2)
    p.add_argument("--heat-branch",choices=("dense","pooled","constant"),default="dense",
                   help="Control the learned heat features only. Preserve the scalar prior and all hard negatives.")
    opts = p.parse_args()
    if opts.epochs<1 or not 0<opts.budget<=1 or min(opts.answer_weight,opts.conflict)<0:
        p.error("Use a valid budget, nonnegative auxiliary weights and positive epoch count")
    fit(opts)
