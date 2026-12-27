"""Manual Linux entry point. Run from the active Conda Python, once per call."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys


def experiment(profile,default_gpu):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,default=default_gpu)
    p.add_argument("--until",default="2026-12-28T08:00:00+08:00")
    a = p.parse_args()
    if sys.platform!="linux" or Path(sys.prefix).name not in {"qwen38-gpu","triad"}:
        raise RuntimeError("Use the assigned project's Linux Conda interpreter")
    if os.environ.get("CONDA_PREFIX") and Path(os.environ["CONDA_PREFIX"]).resolve()!=Path(sys.prefix).resolve():
        raise RuntimeError("The activated Conda environment and selected interpreter must agree")
    sys.dont_write_bytecode = True
    print("Conda",Path(sys.prefix).name,"Python",sys.version.split()[0],flush=True)
    print("CUDA compatibility library present:",(Path(sys.prefix)/"cuda-compat/libcuda.so.1").is_file(),flush=True)
    import ide_run
    if Path(ide_run.__file__).resolve().parent!=Path(__file__).resolve().parent:
        raise RuntimeError("Unrecognized project root")
    ide_run.run(profile,a.gpu,a.until)


if __name__=="__main__":
    experiment("inspect",2)
