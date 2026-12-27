"""Fit small channel adapters through a frozen merger and frozen Qwen decoder.

Every optimizer step sees only labelled source products. No target scores or
labels are used for optimization, validation, early stopping or model selection.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from build_visa import digest
from channel_source import examples,order,prompts
from channel_writer import ChannelWriter,KINDS,region_loss
from fresh_index import local_path,write_json
from qwen_language import Qwen,read_rgb,triad
from qwen_source import coverage
from task_alignment import compare,descriptor


def source_images(dataset,ex,shots):
    photos = [read_rgb(local_path(dataset,ex.image))]
    if shots:
        photos.append(read_rgb(local_path(dataset,ex.support)))
    return photos


@torch.no_grad()
def inputs(net,items,dataset):
    result,checks = {},{}
    for ex in items:
        photos = source_images(dataset,ex,1)
        singles = None
        for s in (0,1):
            batch = net.inputs(photos[:1+s],triad(ex.product,s))
            if net.pair_native:
                views = net.encode_group(batch.pixel_values,batch.image_grid_thw)
            else:
                if singles is None:
                    singles = [net.encode(p) for p in photos]
                views = singles[:s+1]
            query = views[0]
            if s not in checks:
                ctx = net.context(batch,views)
                checks[s] = net.reference_check(batch,ctx,query,views[1] if s else None)
            x = query.before
            ref = views[1].before if s else None
            diff = compare(x,ref)
            score = ex.scores["one" if s else "zero"]
            h = descriptor(score,query.grid).to(x.device)
            gt = coverage(photos[0],local_path(dataset,ex.mask) if ex.mask else None,query.grid).to(x.device)
            if len(gt)!=len(x) or (gt.sum()>0).item()!=bool(ex.label):
                raise ValueError("Invalid training mask projection")
            result[ex.product,ex.index,s] = (views,(x,h,diff,s),gt)
        if len(result)%40==0:
            print("Prepared",len(result),"training views",flush=True)
    return result,checks


def episode(net,writer,example,shots,prepared,images,epoch,seed,aux=True):
    views,parts,area = prepared
    x = parts[0]
    delta,logits = writer(*parts)
    region = region_loss(logits,area)
    # Autograd with respect to the edited input keeps only one decoder graph
    # resident. The chain rule through the trainable writer is applied below.
    edited = (x.float()+delta).to(x.dtype).detach().requires_grad_(True)
    grad = torch.zeros_like(x,dtype=torch.float32)
    values = {"region":float(region.detach())}
    for key,prompt,letters,answer in prompts(example,shots,epoch,seed):
        if not aux and key!="detection":
            continue
        batch = net.inputs(images,prompt)
        ctx = net.context(batch,views)
        z = net.merge_query(edited,views[1] if shots else None)
        options = [net.letters[k] for k in letters]
        choices = net.forward(ctx,z)[options]
        y = torch.tensor([answer],device=x.device)
        ce = F.cross_entropy(choices[None].float()/2.,y)
        g, = torch.autograd.grad(ce,edited)
        if not torch.isfinite(g).all() or not torch.isfinite(ce):
            raise ValueError("Nonfinite gradients or language loss")
        grad.add_(g.float(),alpha=1. if key=="detection" else .5)
        values[key] = float(ce.detach())
        values[key+"_acc"] = int(int(choices.detach().argmax())==answer)
    frac = delta.norm(dim=1)/x.float().norm(dim=1).clamp_min(1e-8)
    if frac.max()>writer.budget+1e-6:
        raise ValueError("Exceeded norm cap")
    values.update(energy=float(frac.detach().mean()),maximum=float(frac.detach().max()),
                  decoder_grad=float(grad.norm()))
    # d CE / d params = (d delta / d params)^T (d CE / d edited).
    # Detaching 'grad' gives exactly the first derivative at the CURRENT edit.
    bridge = (grad.detach()*delta).sum()
    penalty = .05*(frac/writer.budget).square().mean()
    objective = bridge+.20*region+penalty
    return objective,values


def train_one(args,net,kind,items,features,settings):
    started = perf_counter()
    torch.manual_seed(args.seed)
    writer = ChannelWriter(net.width,kind,budget=args.budget).to(net.device)
    opt = torch.optim.AdamW(writer.parameters(),lr=.001,weight_decay=.01)
    count = sum(q.numel() for q in writer.parameters() if q.requires_grad)
    target = args.output/kind
    target.mkdir(exist_ok=False)
    print("Training",kind,count,"parameters on",net.device,flush=True)
    history = []
    for epoch in range(args.epochs):
        metrics = defaultdict(list)
        for step,batch in enumerate(order(items,epoch,args.seed),1):
            opt.zero_grad(set_to_none=True)
            for ex,shots in batch:
                photos = source_images(args.dataset,ex,shots)
                prepared = features[ex.product,ex.index,shots]
                loss,results = episode(net,writer,ex,shots,prepared,photos,epoch,args.seed,not args.binary_only)
                (loss/len(batch)).backward()
                for key,val in results.items():
                    metrics[key].append(val)
            if epoch==0 and step==1:
                if max(metrics["maximum"])!=0 or writer.up.weight.grad.norm()<=0:
                    raise ValueError("Writer must start at identity and receive a decoder gradient")
            norm = torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True)
            metrics["grad_norm"].append(float(norm))
            opt.step()
            if step%10==0:
                print(kind,"epoch",epoch+1,"step",step,"CE",round(mean(metrics["detection"]),4),
                      "max",round(max(metrics["maximum"]),5),"elapsed",int(perf_counter()-started),flush=True)
        stats = {k:(max(v) if k=="maximum" else mean(v)) for k,v in metrics.items()}
        stats.update(epoch=epoch+1,observations={k:len(metrics[k]) for k in ("detection","category","location")})
        history.append(stats)
        print(kind,stats,flush=True)
    if any(p.grad is not None or p.requires_grad for p in net.model.parameters()):
        raise ValueError("A frozen model parameter acquired gradients")
    cfg = dict(settings,kind=kind,parameters=count,epochs=args.epochs,seed=args.seed,budget=args.budget,
               binary_only=args.binary_only,rank=writer.rank,group=writer.group,patch=writer.patch)
    path = target/"adapter.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in writer.state_dict().items()},
              str(path),metadata={"settings":json.dumps(cfg,sort_keys=True)})
    write_json(target/"training.json",dict(settings=cfg,epochs=history,seconds=perf_counter()-started,
               weight_sha256=digest(path),device=str(net.device),
               peak_allocated_mib=torch.cuda.max_memory_allocated()//(1024**2) if net.device.type=="cuda" else None))


def run(args):
    torch.set_num_threads(args.threads)
    if args.epochs<1 or len(set(args.kinds))!=len(args.kinds) or args.output.exists():
        raise ValueError("Expected unique heads, positive epochs and a fresh output")
    items,info = examples(args.dataset,args.maps,args.manifest)
    net = Qwen(args.model,args.device,args.pixels)
    if any(p.requires_grad for p in net.model.parameters()):
        raise ValueError("Base model must be frozen")
    args.output.mkdir(exist_ok=False,parents=True)
    prepared,checks = inputs(net,items,args.dataset)
    cfg = dict(info,model_config=digest(args.model/"config.json"),pixels=args.pixels,width=net.width,
               native_pair=net.pair_native,roles_seed=91,train_images=len(items),training_views=len(prepared))
    write_json(args.output/"inputs.json",dict(settings=cfg,checks=checks,
               source_only=[dict(product=r.product,index=r.index,image=r.image,support=r.support) for r in items]))
    for kind in args.kinds:
        train_one(args,net,kind,items,prepared,cfg)
    write_json(args.output/"complete.json",dict(kinds=args.kinds,settings=cfg))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","maps","model","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--pixels",type=int,default=384**2)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--seed",type=int,default=91)
    p.add_argument("--budget",type=float,default=.05)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--binary-only",action="store_true")
    p.add_argument("--kinds",nargs="+",choices=KINDS,default=["joint","linear","vision","pooled"])
    run(p.parse_args())
