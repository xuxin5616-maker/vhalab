"""Manual Linux Python entry point for a dedicated VS Code workspace.

No package installation, no environment edits and no shell commands. Run the
selected profile once with a Python interpreter in an existing conda environment.
"""
from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import sys


def run(mode,gpu,until):
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"}:
        raise RuntimeError("Choose a remote Linux interpreter in qwen38-gpu or triad.")
    if gpu<0 or os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,str(gpu)):
        raise RuntimeError("Check device allocation and inherited CUDA visibility first.")
    project = Path(__file__).resolve().parent
    if project.parent.name!="code":
        raise ValueError("Expected your work area/code/project layout")
    owner = project.parent.parent
    model = owner/"data"/"checkpoints"/"qwen"/"Qwen3.5-9B"
    if mode=="onevision":
        model = owner/"data"/"checkpoints"/"llava-onevision-qwen2-7b-ov"
    local = owner/"data"/"datasets"/"MVTec-AD"
    data = owner/"data"/"vision_alignment"
    rebuild = mode in {"rebuild","rebuild_local"}
    runs = (data/"rebuilds") if rebuild or mode=="multi" else owner/"outputs"/"vision_alignment"
    for path in (local,data,runs,model):
        if owner not in path.resolve().parents:
            raise ValueError("Path resolves outside the project owner's work area")
    print("Device",gpu,"Interpreter",sys.executable,"Model",model,"Output root",runs,flush=True)
    print("Inputs",dict(mvtec=local.is_dir(),model=(model/"config.json").is_file(),
                        visa=(data/"visa_data").is_dir()),flush=True)
    if mode=="offline" and not local.is_dir():
        raise FileNotFoundError(local)
    if not (model/"config.json").is_file():
        raise FileNotFoundError(model)
    sys.dont_write_bytecode = True
    from native_index import describe
    print("Original VisA layout",describe(owner),flush=True)
    compat = Path(sys.prefix)/"cuda-compat"
    if (compat/"libcuda.so.1").is_file():
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None,[str(compat),os.getenv("LD_LIBRARY_PATH")]))
    import server_run
    if Path(server_run.__file__).resolve().parent!=project:
        raise RuntimeError("Unexpected module origin")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    tag = "llava_7b_" if mode=="onevision" else "q35_9b_"
    out = runs/(tag+("rebuild" if rebuild else mode)+"_"+stamp)
    use_visa = mode=="visa"
    a = Namespace(workspace=owner,model=model,data=data,output=out,device="cuda",gpu=gpu,
                  threads=4,pixels=384**2,until=until,experts_only=False,replicate=use_visa,
                  local_mvtec=local if mode=="offline" else None,batch_edits=1,stage_logs=True,
                  diagnostics=use_visa,ablations=use_visa,dry_run=False,download=use_visa,
                  check_only=mode=="inspect",rebuild=rebuild,local_only=mode=="rebuild_local",
                  study=mode if mode in {"sigtransfer","onevision"} else None,
                  multi=mode=="multi",paths=mode if mode in {"paths","visa_paths"} else None,
                  transfer=mode=="transfer",writer=mode if mode in {"channels","target"} else None)
    print("Mode",mode,"Output",out,flush=True)
    server_run.launch(a)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",required=True,type=int)
    parser.add_argument("--mode",required=True,choices=["inspect","offline","visa","rebuild","rebuild_local","transfer","channels","target","paths","visa_paths","multi","sigtransfer","onevision"])
    parser.add_argument("--until",required=True,help="ISO-8601 time with UTC offset")
    opts = parser.parse_args()
    run(opts.mode,opts.gpu,opts.until)
