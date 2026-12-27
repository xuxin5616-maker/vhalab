"""CPU-only checks. No weights, downloads, GPUs or user images."""
from pathlib import Path
import runpy


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Tests require Python assertions")
    scripts = ("alignment","registration","integration","semantic","projected","visa","qa",
               "task_alignment","budget","defect_types","fresh","matches","writers","reference","onevision","siglip","conditional","ov_eval","heat_rank","correspondence","bridge")
    for script in scripts:
        print("Checking",script,flush=True)
        runpy.run_path(str(Path(__file__).with_name("check_"+script+".py")),run_name="__main__")
    print("All",len(scripts),"unit-test groups passed")
