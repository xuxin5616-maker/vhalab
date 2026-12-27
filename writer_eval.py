"""Compare learned channel writers on identical native 0/1-shot decoder inputs."""
import json
from pathlib import Path

from safetensors import safe_open
import torch

from build_visa import digest
from channel_writer import ChannelWriter,DEFAULT_KINDS,KINDS
from fresh_index import local_path
from fusion_eval import maps_for
from qwen_eval import evaluate,parser


DEFAULT_CONTROLS = ("neutral","shift","opposite","no_diff","channel_shift")
CONTROLS = DEFAULT_CONTROLS+("appearance_shift",)


def load(root,kind,device):
    path = local_path(root,kind+"/adapter.safetensors")
    training = json.loads(local_path(root,kind+"/training.json").read_text(encoding="utf8"))
    if digest(path)!=training["weight_sha256"]:
        raise ValueError("Modified adapter")
    with safe_open(str(path),framework="pt") as f:
        cfg = json.loads(f.metadata()["settings"])
        if cfg!=training["settings"] or cfg["kind"]!=kind:
            raise ValueError("Source configuration mismatch")
        adapter = ChannelWriter(**{k:cfg[k] for k in ("width","kind","patch","group","rank","budget")})
        adapter.load_state_dict({key:f.get_tensor(key) for key in f.keys()},strict=True)
    return adapter.requires_grad_(False).eval().to(device),cfg


class Experiments:
    def __init__(self,args):
        if not args.methods or len(set(args.methods))!=len(args.methods):
            raise ValueError("Require distinct writers or controls")
        trained = {k if k in KINDS else "joint" for k in args.methods}
        self.heads,self.args,self.fields = {},args,{}
        self.meta = summary = json.loads((args.maps/"summary.json").read_text(encoding="utf8"))
        self.product = None
        config = digest(args.model/"config.json")
        archive = {}
        for kind in sorted(trained):
            head,cfg = load(args.writers,kind,args.device)
            if cfg["model_config"]!=config or cfg["pixels"]!=args.pixels:
                raise ValueError("Wrong checkpoint or resolution")
            if cfg["expert"]!=summary["encoder"] and not args.transfer_expert:
                raise ValueError("Flag cross-expert transfer explicitly")
            if cfg["expert"]==summary["encoder"]:
                for m in ("zero","one"):
                    if not torch.allclose(torch.tensor(cfg["calibration"][m]),
                                          torch.tensor(summary["source_calibration"][m]),rtol=1e-5,atol=1e-7):
                        raise ValueError("The same expert requires source-only calibration")
            archive[kind] = digest(args.writers/kind/"adapter.safetensors")
            self.heads[kind] = head
        args.writer_digests = archive
        args.map_summary_sha256 = digest(args.maps/"summary.json")
        if "protocol_index" in summary and summary["protocol_index"]!=digest(args.index):
            raise ValueError("Maps are not for these queries")

    def __call__(self,product,rows,i,query,ref,model):
        if product!=self.product:
            self.fields.clear()
            self.product = product
        mode = "one" if ref is not None else "zero"
        if mode not in self.fields:
            fields,expert = maps_for(self.args.maps,product,rows,mode)
            if expert!=self.meta["encoder"]:
                raise ValueError("Wrong map metadata")
            self.fields[mode] = fields
        data = next(iter(self.heads.values())).prepare(query,self.fields[mode][i],ref.before if ref else None)
        x = data[0]
        for name in self.args.methods:
            head = self.heads[name if name in KINDS else "joint"]
            intervention = name if name in CONTROLS else "aligned"
            delta,_ = head.change(data,query.grid,intervention)
            ratio = delta.norm(dim=-1)/x.float().norm(dim=-1).clamp_min(1e-8)
            if not torch.isfinite(ratio).all() or ratio.max()>head.budget+1e-5:
                raise ValueError("Nonfinite or excessive pre-rounding update")
            edited = (x.float()+delta).to(x)
            yield name,model.merge_query(edited,ref)


if __name__=="__main__":
    p = parser()
    p.description = __doc__
    p.add_argument("--writers",type=Path,required=True)
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--transfer-expert",action="store_true")
    p.add_argument("--methods",choices=KINDS+CONTROLS,nargs="+",default=[*DEFAULT_KINDS,*DEFAULT_CONTROLS])
    a = p.parse_args()
    evaluate(a,Experiments(a))
