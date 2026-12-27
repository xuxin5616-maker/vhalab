"""Qwen35 image matches, LLaVA-OneVision single-view input and Qwen2 answers.

Use the exact same glyph options, prompts and products as in qwen_eval.
Every step is offline. The first image is the only object of the intervention.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from safetensors import safe_open
import torch

from budget_control import contrast_step,neighbors
from build_visa import digest,load_pilot
from fresh_index import local_path,write_json
from frozen_towers import Tower,rgb
from match_alignment import normalized,parse
from match_onevision import N,SIDE,intersections,redistribute,shift,weights
from ov_decoder import assemble,load_decoder
from qa_metrics import summarize
from qwen_eval import MMAD_TASKS,questions,select
from visa_experts import fingerprint


GRID = (1,SIDE,SIDE)
METHODS = ("match","wrong","opposite","visual","shift")


def fetch(ref,idx,forward,reverse,zero):
    """Raster order, split edge cells by observed area; never extrapolate from padding."""
    side = forward.shape[1]
    if (ref.ndim!=2 or ref.shape[0]!=N or idx.shape!=(side,side,3)
            or idx.dtype not in (torch.int16,torch.int32,torch.int64)):
        raise ValueError("Wrong feature bank or index type")
    keys = idx.to(device=ref.device,dtype=torch.long).view(-1,3)
    if keys.min()<0 or keys.max()>=side**2 or not (keys.sort(1).values.diff(dim=1)>0).all():
        raise ValueError("Invalid teacher link")
    if zero:
        raster = torch.arange(side**2,device=ref.device)[:,None]
        if ((forward>0).sum(1).max()>3 or
                (torch.maximum((raster//side-keys//side).abs(),(raster%side-keys%side).abs())<=2).any()):
            raise ValueError("Source or adjacent patch in 0-shot links")
    source = redistribute(ref,reverse)
    return redistribute(source[keys].mean(1),forward)


def proposals(query,reference,score,links,methods,budget=.05):
    """Independent direction and weight nulls. Heat strength uses visible area only."""
    if (not 0<budget<=.1 or not set(methods)<=set(METHODS) or
            score.ndim!=2 or score.shape[0]!=score.shape[1] or score.shape!=links.shape[:2] or
            not ((score>=0)&(score<=1)).all() or not query.is_floating_point()):
        raise ValueError("Bad method, budget, or heat field")
    length = intersections(score.shape[0])
    forward,reverse = [weights(v).to(query.device) for v in (length,length.T)]
    heat = forward@score.to(forward)@forward.T
    z = torch.logit(heat.flatten(),eps=1e-5).clamp(-4,4)
    w = (.5*z).tanh().clamp_min(0)
    q = normalized(query)
    v = fetch(q if reference is None else normalized(reference),links,forward,reverse,reference is None)
    delta = contrast_step(query,q-v,w,budget)
    out = {}
    for k in methods:
        if k=="match":
            step = delta
        elif k=="wrong":
            step = contrast_step(query,q-shift(v),w,budget)
        elif k=="opposite":
            step = -delta
        elif k=="visual":
            step = contrast_step(query,neighbors(query,GRID,reference,group=1),w,budget)
        elif k=="shift":
            step = contrast_step(query,q-v,shift(w),budget)
        else:
            raise ValueError("Unrecognized method")
        ratio = step.norm(dim=-1)/query.float().norm(dim=-1).clamp_min(1e-8)
        if not torch.isfinite(ratio).all() or ratio.max()>budget+1e-6:
            raise ValueError("Unexpected intervention magnitude")
        out[k] = query+step.to(query)
    return out


def lookup(root,product,rows,meta):
    path = local_path(root,product+".safetensors")
    result = {}
    with safe_open(str(path),framework="pt",device="cpu") as f:
        m = f.metadata()
        if m["rows"]!=fingerprint(rows) or m["encoder"]!=meta["encoder"]:
            raise ValueError("Wrong image order or teacher")
        for mode in ("zero","one"):
            s,t = f.get_tensor(mode),f.get_tensor("neighbors_"+mode)
            if s.shape!=(len(rows),meta["grid"],meta["grid"]) or t.shape!=(*s.shape,3):
                raise ValueError("Unexpected teacher geometry")
            result[mode] = s,t
    return result


def responses(dec,images,row,shots,tasks,qa,checks):
    """Keep prediction inputs isolated from the truth and metadata."""
    ref = [images["support"]] if shots else []
    first = [images["rgb"],*ref]
    for task,qi,question,options,answer,pair in questions(row,shots,tasks,qa):
        if shots not in checks:
            checks[shots] = dec.verify(question,first)
            print("Single-view verification",shots,checks[shots],flush=True)
        pieces = dec.text(question,shots)
        for key,q in images.items():
            if key=="support":
                continue
            logits = dec.forward(assemble(pieces,[q,*ref]))[0]
            info = dec.score(logits,options)
            values = info["logits"]
            yield dict(id=row["id"],product=row["product"],gt=row["gt"],task=task,qi=qi,method=key,
                       shots=shots,image_grid=GRID,correct=info["choice"]==answer,target=answer,
                       margin=values[pair[0]]-values[pair[1]] if pair else None,
                       yes=pair[0] if pair else None,no=pair[1] if pair else None,**info)


@torch.no_grad()
def evaluate(args):
    started = perf_counter()
    if args.output.exists() or args.threads<1 or len(set(args.methods))!=len(args.methods):
        raise ValueError("Use a new output and unique methods")
    torch.set_num_threads(args.threads)
    groups = load_pilot(args.index)
    meta = parse(local_path(args.maps,"summary.json"))
    if (meta["encoder"]!="qwen35" or meta["grid"]!=24 or meta["protocol_index"]!=digest(args.index)
            or meta["shots"]!=["zero","one"] or meta["neighbors"]!="top3_raster"
            or meta["count"]!=sum(map(len,groups.values()))):
        raise ValueError("Use Qwen35 matches exported for these images")
    qa = None
    if any(k.startswith("mmad-") for k in args.tasks):
        if not args.mmad or parse(args.index.parent/"audit.json")["annotation_sha256"]!=digest(args.mmad):
            raise ValueError("Use the same annotation release as the pilot")
        qa = json.loads(args.mmad.read_text(encoding="utf-8-sig"))
    if args.smoke:
        first = sorted(groups)[0]
        groups = {first:groups[first]}
    args.output.mkdir(exist_ok=False,parents=True)
    dec,info = load_decoder(args.model,args.device)
    print("Loaded language model",info,flush=True)
    tower = Tower("onevision",args.model).to(args.device)
    if tower.out!=dec.model.config.hidden_size or tower.count!=N:
        raise ValueError("Visual and language widths or counts do not match")
    config = dict(vision="OneVision 26 blocks float32",raster=GRID,view=384,visible=378,
                  anyres=False,images="query then normal, text newline, no visual newline",decoder=info,
                  teacher=meta["encoder"],map_index=digest(args.maps/"summary.json"),maps=meta["generation"],
                  protocol_index=digest(args.index),tasks=args.tasks,methods=args.methods,smoke=args.smoke,
                  source={n:digest(Path(__file__).with_name(n)) for n in ("ov_decoder.py","ov_eval.py",
                         "qwen_language.py","frozen_towers.py","qwen_eval.py","match_onevision.py")})
    write_json(args.output/"config.json",config)
    def encode(name):
        return tower.prefix(rgb(local_path(args.images,name)),[0])[0][0]
    def project(x):
        return tower.project(x[None])[0].to(dec.embed.weight.dtype)
    count,seen,checked = 0,0,{}
    with (args.output/"predictions.jsonl").open("x",encoding="utf8") as stream:
        for category,rows in sorted(groups.items()):
            fields = lookup(args.maps,category,rows,meta)
            normal = encode(rows[0]["reference"])
            ref = project(normal)
            for i in select(rows,1 if args.smoke else None):
                r = rows[i]
                x = encode(r["image"])
                baseline = project(x)
                for shots,tag in enumerate(("zero","one")):
                    s,t = fields[tag]
                    edits = proposals(x,normal if shots else None,s[i],t[i],args.methods)
                    views = {"rgb":baseline,**{k:project(v) for k,v in edits.items()}}
                    if shots:
                        views["support"] = ref
                    for result in responses(dec,views,r,shots,args.tasks,qa,checked):
                        stream.write(json.dumps(result,allow_nan=False)+"\n")
                        count += 1
                seen += 1
                stream.flush()
                if seen<=2 or seen%4==0:
                    print(category,seen,"queries",count,"answers",round(perf_counter()-started,1),"s",flush=True)
    if set(checked)!={0,1} or not count:
        raise ValueError("Missing one of the shot conditions")
    if set(args.tasks)=={"v0","reverse"} and count!=4*seen*(len(args.methods)+1):
        raise ValueError("Incomplete paired evaluation")
    write_json(args.output/"complete.json",dict(records=count,queries=seen,replay=checked,smoke=args.smoke,
               seconds=perf_counter()-started,peak_mib=torch.cuda.max_memory_allocated()//2**20
               if args.device=="cuda" else None))
    summarize(args.output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("model","images","index","maps","output"):
        p.add_argument("--"+label,type=Path,required=True)
    p.add_argument("--mmad",type=Path)
    p.add_argument("--tasks",nargs="+",choices=["v0","reverse",*MMAD_TASKS],default=["v0","reverse"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    evaluate(p.parse_args())
