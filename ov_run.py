"""Launch one offline cross-family test, with a smoke pass before the full split."""
from a_results import file,latest
from cross_domain import locate
from writer_run import require_done


def plan(a,root,previous,images,qa,model):
    dst = a.output
    yield ["preflight","--device",a.device,"--output",dst/"environment.json"]
    yield ["check_all"]
    yield ["check_ov_decoder"]
    cases = []
    for sub in ("","replication"):
        source,folder = previous/sub,dst/sub
        index = source/"index"/"pilot.jsonl"
        maps = folder/"qwen35"
        xy = ["--images",images,"--index",index]
        yield ["fresh_export","--root",root,*xy,"--expert","qwen35","--output",maps]
        common = ["ov_eval","--model",model,*xy,"--mmad",qa,"--maps",maps,
                  "--device",a.device,"--threads",a.threads]
        cases.append((common,folder/"matched",index,maps))
    yield [*cases[0][0],"--smoke","--tasks","v0","reverse","--output",dst/"smoke"]
    for cmd,out,index,maps in cases:
        yield [*cmd,"--tasks","v0","reverse","--output",out/"detection"]
        yield ["paired_answers","--run",out/"detection","--index",index,"--maps",maps,
               "--output",out/"detection.json"]
    for cmd,out,_,_ in cases:
        yield [*cmd,"--tasks","mmad-ad","mmad-cls","mmad-desc","mmad-loc",
               "--methods","match","wrong","opposite","visual","--output",out/"attributes"]
        yield ["option_control","--run",out/"attributes","--output",out/"attributes.json"]


def commands(a):
    root,_,images,_,qa = locate(a.workspace)
    transfer = require_done(latest(a.workspace,"transfer"),
                             ["baseline/complete.json","replication/baseline/complete.json",
                              "index/pilot_hashes.json","replication/index/pilot_hashes.json"])
    model = file(a.workspace,"data/checkpoints/llava-onevision-qwen2-7b-ov")
    require_done(model,["tokenizer.json","config.json"])
    yield from plan(a,root,transfer,images,qa,model)
