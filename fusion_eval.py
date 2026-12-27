"""Measure whether writing score evidence changes actual frozen Qwen answers.

matched uses (expert-0, VLM-0) or (expert-1, VLM-1). The paired support is the
same normal image in both branches. To isolate map-only interventions, use a
fixed --evidence and --no-visual-support. Only query embeddings are replaced.
"""
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch

from fit_gate import tensors
from qwen_eval import evaluate, load_view, parser
from task_alignment import TrustGate, amplitude, compare, descriptor, shift_groups, update, write
from budget_control import corrected, contrast_step, neighbors
from visa_experts import fingerprint


CHOICES = {
    "joint":("joint","task",False),
    "shift":("joint","task",True),
    "raw":("raw","task",False),
    "visual":("joint","visual",False),
    "global":("joint","generic",False),
    "random":("joint","random",False),
    "raw_shift":("raw","task",True),
    "rank":("rank","task",False),
    "rank_shift":("rank_shift","task",False),
    "contrast":("prior","away",False),
    "toward":("prior","toward",False),
    "contrast_shift":("prior","away",True),
    "contrast_rank":("rank","away",False),
    "contrast_rank_shift":("rank","away",True),
}


def load_gate(path,device):
    data,meta = tensors(path)
    cfg = json.loads(meta["settings"])
    gate = TrustGate(cfg["width"],cfg["patch"],cfg["rank"],cfg.get("heat_branch","dense"))
    gate.load_state_dict({k[5:]:v for k,v in data.items() if k.startswith("gate.")},strict=True)
    axes = {k[5:]:v.to(device) for k,v in data.items() if k.startswith("axis.")}
    axes["random"] = torch.randn(cfg["slots"],cfg["width"],
                                  generator=torch.Generator().manual_seed(91)).to(device)
    return gate.to(device).requires_grad_(False).eval(),axes,cfg


def maps_for(path,product,rows,mode):
    # Never open the ground truth or labels stored alongside detector maps.
    with safe_open(str(path/(product+".safetensors")),framework="pt") as f:
        info = f.metadata()
        if info["rows"]!=fingerprint(rows):
            raise ValueError("Map order differs from query order")
        if mode not in f.keys():
            raise ValueError("This expert does not provide "+mode)
        x = f.get_tensor(mode)
    if x.ndim!=3 or len(x)!=len(rows) or not torch.all((0<=x)&(x<=1)):
        raise ValueError("Require one calibrated continuous heatmap per image")
    return x,info["encoder"]


class Variants:
    def __init__(self,args):
        self.args = args
        self.gate,self.axes,self.cfg = load_gate(args.gate,args.device)
        if sha256((args.model/"config.json").read_bytes()).hexdigest()!=self.cfg["model_config"]:
            raise ValueError("Gate was trained on a different model")
        if args.pixels!=self.cfg["pixels"]:
            raise ValueError("Resolution budget differs from training")
        self.maps = {}
        self.support = None
        self.product = None
        if args.gate_only_support and (args.evidence!="one" or args.reuse is None):
            raise ValueError("Gate-only support requires a fixed one-reference map and a cached normal")
        if len(set(args.methods))!=len(args.methods):
            raise ValueError("Duplicate interventions")
        self.experiment = json.loads((args.maps/"summary.json").read_text(encoding="utf-8"))
        if not args.transfer_expert and (self.experiment["encoder"]!=self.cfg["expert"] or
                self.experiment["source_calibration"]!=self.cfg["levels"]):
            raise ValueError("Different expert or score calibration. Use --transfer-expert for a labeled transfer test")

    def __call__(self,product,rows,i,query,ref,model):
        mode = self.args.evidence
        if mode=="matched":
            mode = "zero" if ref is None else "one"
        if product!=self.product:
            self.maps.clear()
            self.support = None
            self.product = product
        if mode not in self.maps:
            x,enc = maps_for(self.args.maps,product,rows,mode)
            if enc!=self.experiment["encoder"]:
                raise ValueError("Inconsistent score metadata")
            self.maps[mode] = x
        score = self.maps[mode][i]
        r = None if self.args.no_visual_support or ref is None else ref.before
        if self.args.gate_only_support and ref is None:
            if self.support is None:
                self.support = load_view(self.args.reuse/"views"/(product+"_support.safetensors"),model)
            r = self.support.before
        alternative,neighbor = None,None
        for key in self.args.methods:
            method,axis,shift = CHOICES[key]
            if method in ("joint","raw"):
                edited = write(query,self.gate,self.axes[axis],score,r,method=method,shifted=shift,
                               budget=self.cfg["budget"])
            else:
                # Holding the complete query grid and its score histogram fixed.
                x = query.before
                if alternative is None:
                    desc = descriptor(score,query.grid,self.gate.patch,2).to(x.device)
                    alternative = {"prior":self.gate.prior(desc)}
                if method not in alternative:
                    alternative.update(corrected(self.gate,x,desc,compare(x,r),query.grid))
                weight = amplitude(alternative[method],desc)
                if shift:
                    weight = shift_groups(weight,query.grid,2)
                if axis=="task":
                    step = update(x,weight,self.axes[axis],self.cfg["budget"])
                else:
                    if neighbor is None:
                        neighbor = neighbors(x,query.grid,r)
                    step = contrast_step(x,neighbor,weight,self.cfg["budget"])
                    if axis=="toward":
                        step = -step
                edited = x+step.to(x)
            yield key,model.merge_query(edited,ref)


if __name__=="__main__":
    p = parser()
    p.description = __doc__
    p.add_argument("--gate",type=Path,required=True)
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--methods",nargs="+",choices=sorted(CHOICES),default=["joint","shift","raw","visual"])
    p.add_argument("--evidence",choices=["zero","one","group","matched"],default="matched")
    support = p.add_mutually_exclusive_group()
    support.add_argument("--no-visual-support",action="store_true")
    support.add_argument("--gate-only-support",action="store_true",
                         help="Use the one cached reference for the gate even under a single-image language prompt")
    p.add_argument("--transfer-expert",action="store_true",help="Explicit test on an unseen expert")
    arguments = p.parse_args()
    evaluate(arguments,Variants(arguments))
