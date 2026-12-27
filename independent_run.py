"""Independent visual teacher on the same disjoint cohorts and decoder.

All training occurs on a previously fixed subset of MVTec. No ground-truth
VisA questions, masks or labels are used to train or choose an adapter.
"""
from a_results import file,latest
from cross_domain import locate
from multi_run import completed
from writer_run import require_done


def plan(a,generated,transfer,images,qa):
    run = a.output
    model = ["--model",a.model,"--device",a.device,"--threads",a.threads,"--pixels",a.pixels]
    yield ["preflight","--device",a.device,"--output",run/"environment.json","--model",a.model]
    yield ["check_all"]
    groups = []
    for sub in ("","replication"):
        folder,previous = run/sub,transfer/sub
        index = previous/"index"/"pilot.jsonl"
        maps = folder/"siglip"
        xy = ["--images",images,"--index",index]
        yield ["fresh_export","--root",generated/"dataset",*xy,"--expert","siglip","--output",maps]
        data = [*model,*xy,"--mmad",qa,"--maps",maps,"--batch-edits",a.batch_edits,"--reuse",previous/"baseline"]
        groups.append((folder,index,maps,data))
    # Complete both parameter-free tests before fitting any model.
    for label in ("matched","trained"):
        if label=="trained":
            yield ["train_writers",*model,"--dataset",a.workspace/"data"/"datasets"/"MVTec-AD",
                   "--maps",generated/"source_siglip","--output",run/"writers"]
        for folder,index,maps,data in groups:
            dest = folder/label
            if label=="matched":
                cmds = ["matched_qa",*data]
                classify = [*cmds,"--methods","match","wrong","opposite","visual","shift"]
                attrs = [*cmds,"--methods","match","wrong","opposite","visual"]
            else:
                classify = ["writer_eval",*data,"--writers",run/"writers"]
                attrs = [*classify,"--methods","joint","linear","vision","pooled","shift","neutral"]
            yield [*classify,"--tasks","v0","reverse","--output",dest/"detection"]
            yield ["paired_answers","--run",dest/"detection","--index",index,
                   "--maps",maps,"--output",dest/"detection.json"]
            yield [*attrs,"--tasks","mmad-ad","mmad-cls","mmad-desc","mmad-loc","--output",dest/"attributes"]
            yield ["option_control","--run",dest/"attributes","--output",dest/"attributes.json"]


def prepared(a):
    _,_,images,_,qa = locate(a.workspace)
    base = require_done(latest(a.workspace,"transfer"),
                        ["baseline/complete.json","replication/baseline/complete.json"])
    generated = require_done(completed(a.workspace),["source_siglip/bottle.safetensors","dataset/review.html",
                                                     "metrics/report.json"])
    for folder in (base,file(base,"replication")):
        require_done(folder,["index/pilot_hashes.json","index/pilot.jsonl"])
    return generated,base,images,qa


def commands(a):
    yield from plan(a,*prepared(a))
