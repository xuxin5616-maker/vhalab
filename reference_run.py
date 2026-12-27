"""Manual 9B ablation profiles, requiring completed upstream evaluations."""
from a_results import file,latest
from native_index import find_native
from writer_run import require_done


def plan(a,source,groups,images,qa):
    yield ["preflight","--device",a.device,"--output",a.output/"environment.json","--model",a.model]
    yield ["check_all"]
    for name,base in groups:
        run = a.output/name
        yield ["reference_paths","--model",a.model,"--pixels",a.pixels,"--threads",a.threads,"--device",a.device,
               "--images",images,"--index",base/"index"/"pilot.jsonl","--reuse",base/"baseline",
               "--maps",base/"texture","--gate",source/"fit"/"gate.safetensors","--output",run,
               *(["--mmad",qa] if qa else [])]
        yield ["reference_effects","--source",source/"qwen_source","--maps",source/"teacher_source",
               "--base",base/"fusion","--run",run,"--output",a.output/(name+".json")]


def commands(a):
    base = require_done(latest(a.workspace,"offline"),["qwen_source/manifest.json",
                        "fit/gate.safetensors","teacher_source/bottle.safetensors","fusion/complete.json"])
    if a.paths=="paths":
        yield from plan(a,base,[("M",base)],find_native(a.workspace)["mvtec"],None)
    elif a.paths=="visa_paths":
        from cross_domain import locate
        _,fit,images,_,qa = locate(a.workspace)
        if fit.parent!=base:
            raise ValueError("Changed source fit")
        test = require_done(latest(a.workspace,"transfer"),
                            ["fusion/complete.json","replication/fusion/complete.json"])
        yield from plan(a,base,[("A",test),("B",file(test,"replication"))],images,qa)
    else:
        raise ValueError("Unknown reference profile")
