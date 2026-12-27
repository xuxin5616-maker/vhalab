"""Separate training and evaluation profiles, using only completed upstream runs."""
from a_results import file,latest
from native_index import find_native


def require_done(folder,expected):
    if not folder or not all(file(folder,item).is_file() for item in expected):
        raise ValueError("An upstream experiment is missing or incomplete")
    return folder


def prepared(a):
    owner = a.workspace
    offline = require_done(latest(owner,"offline"),["baseline/complete.json","order.json",
                           "teacher_source/bottle.safetensors","texture/summary.json"])
    if a.writer=="channels":
        return offline,None,None,None
    if a.writer!="target":
        raise ValueError("Unknown channel experiment")
    from cross_domain import locate
    _,fit,images,_,qa = locate(owner)
    if fit.parent!=offline:
        raise ValueError("Wrong source model")
    training = require_done(latest(owner,"channels"),["writers/complete.json","detection.json"])
    transfer = require_done(latest(owner,"transfer"),["baseline/complete.json","replication/baseline/complete.json"])
    return training,transfer,images,qa


def plan(a,base,transfer,images,qa):
    target = a.output
    model = ["--model",a.model,"--device",a.device,"--pixels",a.pixels,"--threads",a.threads]
    yield ["preflight","--device",a.device,"--output",target/"environment.json","--model",a.model]
    yield ["check_all"]
    if a.writer=="channels":
        dataset = find_native(a.workspace)["mvtec"]
        heads = target/"writers"
        yield ["train_writers",*model,"--dataset",dataset,"--maps",base/"teacher_source","--output",heads]
        folders = [(target,base,dataset)]
    else:
        heads = base/"writers"
        folders = [(target,transfer,images),(target/"replication",transfer/"replication",images)]
    for out,ref,root in folders:
        index = ref/"index"/"pilot.jsonl"
        common = ["writer_eval",*model,"--writers",heads,"--reuse",ref/"baseline",
                  "--images",root,"--index",index,"--maps",ref/"texture","--batch-edits",a.batch_edits]
        if qa:
            common += ["--mmad",qa]
        # Each stage has its own output, keeping completed measures if a later stage stops.
        yield [*common,"--tasks","v0","reverse","--output",out/"detection"]
        yield ["paired_answers","--run",out/"detection","--maps",ref/"texture",
               "--index",index,"--output",out/"detection.json"]
        if qa:
            yield [*common,"--tasks","mmad-cls","mmad-loc","mmad-desc","mmad-ad",
                   "--methods","joint","linear","vision","pooled","shift","neutral","--output",out/"attributes"]
            yield ["option_control","--run",out/"attributes","--output",out/"attributes.json"]
            cross = list(common)
            cross[cross.index("--maps")+1] = ref/"qwen35"
            yield [*cross,"--transfer-expert","--tasks","v0","reverse","--methods","joint","linear","vision",
                   "pooled","shift","--output",out/"unseen"]
            yield ["paired_answers","--run",out/"unseen","--maps",ref/"qwen35",
                   "--index",index,"--output",out/"unseen.json"]


def commands(a):
    yield from plan(a,*prepared(a))
