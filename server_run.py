"""Manual, reproducible one-command pipeline. No installation or scheduling.

Pass a new run directory. On the shared Linux host, output, caches and any
optional dataset downloads must remain under the experiment owner's folder.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
ABLATIONS = {
    "pooled":["--heat-branch","pooled"],
    "constant":["--heat-branch","constant"],
    "no_answer":["--answer-weight",0],
    "no_conflict":["--conflict",0],
    "local":["--answer-weight",0,"--conflict",0],
    "seed173":["--seed",173],
    "seed347":["--seed",347],
}


def offline_commands(a):
    """Train on four source products, evaluate on the remaining eleven."""
    run,images = a.output,a.local_mvtec
    index = run/"index"
    runtime = ["--device",a.device,"--threads",a.threads]
    q = ["--model",a.model,"--pixels",a.pixels,*runtime]
    xy = ["--images",images,"--index",index/"pilot.jsonl"]
    ex = run/"texture"
    b = run/"baseline"
    g = run/"fit"/"gate.safetensors"
    yield ["preflight","--device",a.device,"--output",run/"environment.json","--model",a.model]
    yield ["check_all"]
    yield ["mvtec_hold","--images",images,"--output",index]
    yield ["check_visa_files",*xy,"--output",index/"pilot_hashes.json"]
    yield ["check_qa_model",*q,*xy,"--grad","--output",run/"forward_check.json"]
    yield ["visa_experts",*xy,*runtime,"--source",images,"--encoder","texture",
           "--weights",images,"--output",ex]
    yield ["source_maps","--weights",images,"--dataset",images,"--encoder","texture",
           "--calibration",ex/"summary.json",*runtime,"--output",run/"teacher_source"]
    yield ["qwen_source",*q,"--dataset",images,"--output",run/"qwen_source"]
    yield ["fit_gate","--source",run/"qwen_source","--maps",run/"teacher_source",
           "--output",run/"fit",*runtime]
    yield ["qwen_eval",*q,*xy,"--output",b,"--cache"]
    yield ["evaluate_budget",*xy,"--gate",g,"--threads",a.threads,"--baseline",b,
           "--experts",ex,"--output",run/"budget","--fields"]
    inject = ["fusion_eval",*q,*xy,"--reuse",b,"--maps",ex,"--gate",g,
              "--batch-edits",a.batch_edits,"--methods","joint","shift","raw","rank","rank_shift","contrast"]
    yield [*inject,"--output",run/"fusion"]
    yield ["analysis_stats","--index",index,"--experts",ex,"--baseline",b,"--fusion",run/"fusion",
           "--output",run/"analysis.json"]
    yield [*inject,"--tasks","reverse","--output",run/"reverse"]
    yield ["order_control","--base",run/"fusion","--reverse",run/"reverse","--output",run/"order.json"]


def commands(a):
    if getattr(a,"study",None)=="onevision":
        from ov_run import commands as onevision_commands
        yield from onevision_commands(a)
        return
    if getattr(a,"study",None)=="sigtransfer":
        from independent_run import commands as independent_commands
        yield from independent_commands(a)
        return
    if getattr(a,"multi",False):
        from multi_run import commands as extra_commands
        yield from extra_commands(a)
        return
    if getattr(a,"paths",None):
        from reference_run import commands as reference_commands
        yield from reference_commands(a)
        return
    if getattr(a,"writer",None):
        from writer_run import commands as writer_commands
        yield from writer_commands(a)
        return
    if getattr(a,"transfer",False):
        from cross_domain import commands as transfer_commands
        yield from transfer_commands(a)
        return
    if getattr(a,"rebuild",False):
        yield ["preflight","--device",a.device,"--output",a.output/"environment.json","--model",a.model]
        yield ["check_all"]
        if getattr(a,"local_only",False):
            yield ["local_annotations","--workspace",a.workspace,"--output",a.output]
        else:
            yield ["native_index","--workspace",a.workspace,"--output",a.output,"--download-metadata"]
        dataset = a.output/"dataset"
        base = ["fresh_scores","--root",dataset,"--source",a.workspace/"data"/"datasets"/"MVTec-AD",
                "--device",a.device,"--threads",a.threads]
        yield [*base,"--encoder","texture"]
        yield [*base,"--encoder","qwen35","--weights",a.model]
        yield ["fresh_audit","--root",dataset,"--experts","texture","qwen35"]
        return
    if getattr(a,"check_only",False):
        yield ["preflight","--device",a.device,"--output",a.output/"environment.json","--model",a.model]
        return
    if getattr(a,"local_mvtec",None):
        yield from offline_commands(a)
        return
    run, d = a.output, a.data
    index = run/"index"
    source = d/"mvtec_research"
    images = d/"visa_data"
    dataset = run/"VisA_MMAD_192"
    maps = [run/"visa_dino",run/"visa_rn18"]
    runtime = ["--device",a.device,"--threads",a.threads]
    manifest = ["--manifest",source/"manifest.json"]
    yield ["preflight","--device",a.device,"--output",run/"environment.json",
           *([] if a.experts_only else ["--model",a.model])]
    yield ["check_all"]
    yield ["prepare_public","--data",d,"--download" if a.download else "--offline"]
    yield ["build_visa","--split",d/"1cls.csv","--mmad",d/"mmad.json","--output",index]
    yield ["reference_draws","--index",index,"--output",index/"draws.jsonl"]
    xy = ["--images",images,"--index",index/"pilot.jsonl"]
    yield ["check_visa_files",*xy,"--output",index/"pilot_hashes.json"]
    for expert,path,folder in zip(("dino","rn18"),maps,("dinov2_s","resnet18")):
        yield ["visa_experts",*xy,*runtime,"--source",source,"--source-manifest",source/"manifest.json",
               "--encoder",expert,"--weights",d/folder,"--output",path]
    yield ["anomaly_dino",*xy,*runtime,"--draws",index/"draws.jsonl",
           "--weights",d/"dinov2_s","--output",run/"sensitivity"]
    yield ["package_pilot","--images",images,"--index",index,"--dino",maps[0],"--rn18",maps[1],
           "--mmad",d/"mmad.json","--output",dataset]
    yield ["review_gallery","--root",dataset]
    stats = ["analysis_stats","--index",index,"--experts",*maps]
    hold = run/"replication"
    independent = hold/"index"
    more = ["--images",images,"--index",independent/"pilot.jsonl"]
    additional = [hold/"visa_dino",hold/"visa_rn18"]
    if a.replicate:
        yield ["prepare_public","--data",d,"--download" if a.download else "--offline","--offset",8]
        yield ["build_visa","--split",d/"1cls.csv","--mmad",d/"mmad.json","--output",independent,"--offset",8]
        yield ["check_visa_files",*more,"--output",independent/"pilot_hashes.json",
               "--previous",index/"pilot_hashes.json"]
        for expert,path,folder,prior in zip(("dino","rn18"),additional,("dinov2_s","resnet18"),maps):
            yield ["visa_experts",*more,*runtime,"--source",source,"--source-manifest",source/"manifest.json",
                   "--encoder",expert,"--weights",d/folder,"--output",path,
                   "--source-calibration",prior/"summary.json"]
        yield ["package_pilot","--images",images,"--index",independent,"--dino",additional[0],"--rn18",additional[1],
               "--mmad",d/"mmad.json","--output",hold/"VisA_MMAD_192"]
        yield ["review_gallery","--root",hold/"VisA_MMAD_192"]
    if a.experts_only:
        yield [*stats,"--output",run/"analysis.json"]
        if a.replicate:
            yield ["analysis_stats","--index",independent,"--experts",*additional,"--output",hold/"analysis.json"]
        return
    # The decoder is released when each Python process exits.
    model = ["--model",a.model,"--pixels",a.pixels,*runtime]
    baseline = run/"baseline"
    fused = run/"fusion"
    gate = run/"fit"/"gate.safetensors"
    inputs = [*xy,*model]
    yield ["check_qa_model",*inputs,"--grad","--output",run/"forward_check.json"]
    yield ["source_maps","--weights",d/"dinov2_s","--dataset",source,*manifest,
           "--encoder","dino","--calibration",maps[0]/"summary.json",*runtime,"--output",run/"teacher_source"]
    yield ["qwen_source",*model,"--dataset",source,*manifest,"--output",run/"qwen_source"]
    yield ["fit_gate","--source",run/"qwen_source","--maps",run/"teacher_source",
           "--output",run/"fit",*runtime]
    yield ["qwen_eval",*inputs,"--mmad",d/"mmad.json","--tasks","v0","mmad-ad","mmad-loc",
           "--output",baseline,"--cache"]
    fixed = ["--gate",gate,"--threads",a.threads]
    yield ["evaluate_gate",*xy,*fixed,"--baseline",baseline,"--experts",*maps,"--output",run/"gate_external.json"]
    yield ["evaluate_budget",*xy,*fixed,"--baseline",baseline,"--experts",*maps,
           "--output",run/"budget","--fields"]
    yield ["region_strata",*xy,"--budget",run/"budget","--cutoff",index/"pilot_hashes.json",
           "--output",run/"strata.json"]
    if a.ablations:
        for tag,extra in ABLATIONS.items():
            target = run/"ablations"/tag
            yield ["fit_gate","--source",run/"qwen_source","--maps",run/"teacher_source",
                   "--output",target,*runtime,*extra]
            yield ["evaluate_budget",*xy,"--gate",target/"gate.safetensors","--threads",a.threads,
                   "--baseline",baseline,"--experts",*maps,"--output",target/"budget"]
        yield ["ablation_summary","--main",run/"budget","--others",run/"ablations",
               "--output",run/"ablations"/"summary.json"]
    inject = ["fusion_eval",*inputs,"--reuse",baseline,"--maps",maps[0],"--gate",gate,
              "--batch-edits",a.batch_edits,"--mmad",d/"mmad.json"]
    yield [*inject,"--output",fused,"--methods","joint","shift","raw","visual"]
    yield [*inject,"--output",run/"other_prompts","--tasks","reverse","mmad-ad",
           "mmad-loc","--methods","joint","shift","--per-label",2]
    yield ["order_control","--base",fused,"--reverse",run/"other_prompts","--output",run/"order.json"]
    yield ["option_control","--run",run/"other_prompts","--output",run/"mmad_controls.json"]
    threshold = ["source_thresholds","--source",run/"qwen_source","--maps",run/"teacher_source"]
    yield [*threshold,"--index",index/"pilot.jsonl","--expert",maps[0],"--results",fused,
           "--output",run/"thresholds.json"]
    yield [*stats,"--baseline",baseline,"--fusion",fused,"--output",run/"analysis.json"]
    yield ["review_gallery","--root",dataset,"--name","alignment_review.html","--qa",baseline,fused,
           "--fields",run/"budget"]
    if a.diagnostics:
        yield ["diagnose_answers",*inputs,"--per-label",1,"--shots",1,"--limit",16,"--output",run/"prefixes"]
        cross = [*inject,"--methods","joint","shift","--per-label",2]
        yield [*cross,"--output",run/"expert_only","--shots",0,"--evidence","one","--gate-only-support"]
        yield [*cross,"--output",run/"language_only","--shots",1,"--evidence","zero","--no-visual-support"]
        yield ["shot_factors","--base",fused,"--expert",run/"expert_only","--language",run/"language_only",
               "--output",run/"factors.json"]
        yield [*inject,"--output",run/"attributes","--tasks","mmad-cls","mmad-desc","mmad-loc",
               "--methods","raw","contrast","contrast_shift","toward","--per-label",2]
        yield ["option_control","--run",run/"attributes","--output",run/"attributes.json"]
    if a.replicate:
        yield ["qwen_eval",*more,*model,"--mmad",d/"mmad.json","--tasks","v0",
               "--output",hold/"baseline","--cache"]
        yield ["evaluate_budget",*more,*fixed,"--baseline",hold/"baseline","--experts",*additional,
               "--previous",index/"pilot_hashes.json","--output",hold/"budget","--fields"]
        yield ["region_strata",*more,"--budget",hold/"budget","--cutoff",index/"pilot_hashes.json",
               "--output",hold/"strata.json"]
        yield ["analysis_stats","--index",independent,"--experts",*additional,"--baseline",hold/"baseline",
               "--output",hold/"analysis.json"]
        yield [*threshold,"--index",independent/"pilot.jsonl","--expert",additional[0],"--results",hold/"baseline",
               "--output",hold/"thresholds.json"]
        yield ["review_gallery","--root",hold/"VisA_MMAD_192","--name","alignment_review.html",
               "--qa",hold/"baseline","--fields",hold/"budget"]


def launch(a):
    cutoff = None
    if a.until:
        deadline = datetime.fromisoformat(a.until)
        if deadline.tzinfo is None:
            raise ValueError("Use a timezone-aware deadline")
        cutoff = deadline.timestamp()
        if not a.dry_run and cutoff<=time.time():
            raise ValueError("The requested compute window has closed")
    a.output = a.output.resolve()
    a.data = a.data.resolve()
    if a.model:
        a.model = a.model.resolve()
    if a.output.exists() and not a.dry_run:
        raise FileExistsError("Choose a fresh run folder. Existing results are never overwritten")
    if a.data==a.output or a.output in a.data.parents:
        raise ValueError("Keep data outside the new run folder")
    if sys.platform.startswith("linux") and not a.dry_run:
        home = a.workspace.resolve()
        for path in [a.output]+([a.data] if a.download else []):
            if home not in path.parents:
                raise ValueError("Shared-server writes must be under the assigned workspace")
    plan = [[sys.executable,"-B","-u",str(ROOT/(name+".py")),*map(str,argv)]
            for name,*argv in commands(a)]
    if not all(Path(cmd[3]).is_file() for cmd in plan):
        raise ValueError("Missing entry point")
    if a.dry_run:
        for command in plan:
            print(shlex.join(command))
        return
    if not a.experts_only and not (a.model/"config.json").is_file():
        raise ValueError("Missing local model checkpoint")
    a.output.mkdir(parents=True,exist_ok=False)
    cache = a.output/"runtime"
    cache.mkdir()
    env = os.environ.copy()
    for key in ("HF_HOME","TORCH_HOME","MPLCONFIGDIR","TMPDIR","TEMP","TMP",
                "TRITON_CACHE_DIR","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR","XDG_CACHE_HOME"):
        env[key] = str(cache/key)
        Path(env[key]).mkdir()
    env.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if a.device=="cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    print("Device",a.device,"CUDA_VISIBLE_DEVICES",env.get("CUDA_VISIBLE_DEVICES","inherited"),flush=True)
    with (a.output/"commands.log").open("x",encoding="utf-8") as journal:
        for i,cmd in enumerate(plan,1):
            print(f"[{i}/{len(plan)}]",shlex.join(cmd),flush=True)
            journal.write(shlex.join(cmd)+"\n")
            journal.flush()
            seconds = None if cutoff is None else cutoff-time.time()
            if seconds is not None and seconds<=0:
                journal.write("Stopped before this stage at the requested time\n")
                return
            try:
                if getattr(a,"stage_logs",False):
                    name = f"{i:02d}_{Path(cmd[3]).stem}.log"
                    with (a.output/name).open("xb") as stream:
                        subprocess.run(cmd,cwd=ROOT,env=env,check=True,timeout=seconds,
                                       stdout=stream,stderr=subprocess.STDOUT)
                else:
                    subprocess.run(cmd,cwd=ROOT,env=env,check=True,timeout=seconds)
                journal.write("Completed stage "+str(i)+"\n")
                journal.flush()
                if i==1 and getattr(a,"stage_logs",False):
                    import json
                    info = json.loads((a.output/"environment.json").read_text(encoding="utf-8"))
                    print(info,flush=True)
                    if a.device=="cuda" and not getattr(a,"check_only",False) and info["free_mib"]<24576:
                        raise RuntimeError("Too little free memory for a single-GPU 9B run")
            except subprocess.CalledProcessError:
                if getattr(a,"stage_logs",False):
                    with (a.output/name).open("rb") as log:
                        log.seek(max(0,log.seek(0,2)-3000))
                        print(log.read().decode("utf8","replace"),flush=True)
                journal.write("Stage failed "+str(i)+"\n")
                raise
            except subprocess.TimeoutExpired:
                # subprocess.run kills and waits for this process only.
                journal.write("Interrupted this stage at the requested time. Partial outputs are incomplete.\n")
                print("Compute window closed. The current stage is incomplete.",flush=True)
                return
    print("Complete",a.output,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--workspace",type=Path,default=ROOT,help="Owner's assigned base folder on a shared Linux host")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--pixels",type=int,default=384*384)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--until",help="Optional ISO-8601 deadline with explicit timezone for this immediate run")
    p.add_argument("--gpu",type=int,help="Single physical GPU index. Otherwise inherit current visibility")
    p.add_argument("--experts-only",action="store_true")
    p.add_argument("--replicate",action="store_true",help="Evaluate a second disjoint cohort with shared normals")
    p.add_argument("--diagnostics",action="store_true",help="Additional factorial, generation and attribute controls")
    p.add_argument("--ablations",action="store_true",help="Source losses, heat encoding and training seed controls")
    p.add_argument("--batch-edits",type=int,default=1,help="Maximum number of parallel interventions for one prompt")
    p.add_argument("--download",action="store_true",help="Explicitly fetch missing research data and expert weights")
    p.add_argument("--local-mvtec",type=Path,help="Offline four-to-eleven MVTec test with a texture expert")
    p.add_argument("--stage-logs",action="store_true",help="Keep an individual text log beside each run")
    p.add_argument("--dry-run",action="store_true",help="Print the exact plan without writing or loading data")
    args = p.parse_args()
    if args.local_mvtec and (args.download or args.experts_only or args.replicate or args.ablations or args.diagnostics):
        p.error("--local-mvtec is a separate offline protocol")
    if not args.experts_only and args.model is None:
        p.error("--model is required for language experiments")
    if (args.diagnostics or args.ablations) and args.experts_only:
        p.error("Language and gate controls require a model")
    if args.threads<1 or args.batch_edits<1 or args.pixels<65536 or (args.gpu is not None and (args.gpu<0 or args.device!="cuda")):
        p.error("Invalid device, GPU, threads or pixel budget")
    launch(args)
