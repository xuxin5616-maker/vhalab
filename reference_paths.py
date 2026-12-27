"""Separate the three ways one normal reference can enter fixed-axis fusion.

H=1 changes only the detector map. D=1 permits comparison of visual
tokens in the adapter. V=1 uses the native two-image prompt and packed tokens.
The D branch sees the same normal image in both cases. Its encoding follows
the original tower convention (standalone if V=0, packed if V=1).
"""
from pathlib import Path
import json
from itertools import product

from build_visa import digest
from fusion_eval import load_gate, maps_for
from qwen_eval import evaluate, load_view, parser
from task_alignment import write


class ReferencePaths:
    def __init__(self,a):
        if not a.reuse or a.shots!=[0,1] or a.tasks!=["v0"] or a.batch_edits!=1:
            raise ValueError("Use cached RGB and both shots, v0, one edit at a time")
        self.args = a
        self.gate,self.axes,self.cfg = load_gate(a.gate,a.device)
        self.experiment = json.loads((a.maps/"summary.json").read_text(encoding="utf8"))
        if (digest(a.model/"config.json")!=self.cfg["model_config"] or a.pixels!=self.cfg["pixels"]
                or self.experiment["encoder"]!=self.cfg["expert"]
                or self.experiment["source_calibration"]!=self.cfg["levels"]):
            raise ValueError("Use the original expert, calibration, model and resolution")
        a.gate_sha256 = digest(a.gate)
        a.map_summary_sha256 = digest(a.maps/"summary.json")
        self.product = None

    def __call__(self,category,rows,i,query,ref,model):
        if self.product!=category:
            self.product = category
            self.scores = []
            for mode in ("zero","one"):
                x,enc = maps_for(self.args.maps,category,rows,mode)
                if enc!=self.cfg["expert"]:
                    raise ValueError("Unregistered expert")
                self.scores.append(x)
            self.single = load_view(self.args.reuse/"views"/(category+"_support.safetensors"),model)
        normal = self.single if ref is None else ref
        for h,d in product((0,1),repeat=2):
            for key in ("joint","shift"):
                z = write(query,self.gate,self.axes["task"],self.scores[h][i],
                          normal.before if d else None,method="joint",shifted=key=="shift",
                          budget=self.cfg["budget"])
                yield f"{key}{h}{d}",model.merge_query(z,ref)


if __name__=="__main__":
    cli = parser()
    cli.description = __doc__
    cli.add_argument("--gate",type=Path,required=True)
    cli.add_argument("--maps",type=Path,required=True)
    args = cli.parse_args()
    evaluate(args,ReferencePaths(args))
