"""Frozen 9B transfer to two disjoint VisA cohorts; only previously audited inputs."""
from pathlib import Path

from a_results import file,latest,read
from build_visa import digest
from local_annotations import inputs
from native_index import find_native


def locate(owner):
    rebuilt = latest(owner,"rebuild")
    trained = latest(owner,"offline")
    if not rebuilt or not trained:
        raise FileNotFoundError("Need completed local rebuild and source training")
    ds = file(rebuilt,"dataset")
    audit = read(ds,"checks.json")
    if (not audit or [audit[k] for k in ("queries","references","masks")]!=[2162,12,1200] or
            any(audit["experts"].get(e,{}).get("map_count")!=4324 for e in ("texture","qwen35"))):
        raise ValueError("Expected a complete audit of both fresh VisA experts")
    fit = file(trained,"fit")
    if not file(fit,"gate.safetensors").is_file() or not read(fit,"summary.json"):
        raise FileNotFoundError("Incomplete source fit")
    split,qa,_ = inputs(owner)
    meta = read(ds,"index_complete.json")
    if (meta["rgb_order_sha256"]!=audit["photo_index_sha256"] or digest(split)!=meta["split_sha256"]
            or digest(qa)!=meta["annotation_sha256"]):
        raise ValueError("Metadata or cohort changed after regeneration")
    for e in ("qwen35","texture"):
        path = file(ds,"heatmaps/"+e+"/complete.json")
        if digest(path)!=audit["experts"][e]["complete_sha256"]:
            raise ValueError("Changed map provenance")
    return ds,fit,find_native(owner)["images"],split,qa


def plan(a,root,fit,images,split,qa):
    """Every command runs once in the current process tree with an explicit cutoff."""
    target = a.output
    runtime = ["--device",a.device,"--threads",a.threads]
    model = ["--model",a.model,"--pixels",a.pixels,*runtime]
    gate = fit/"gate.safetensors"
    yield ["preflight","--device",a.device,"--output",target/"environment.json","--model",a.model]
    yield ["check_all"]
    yield ["paired_answers","--run",fit.parent/"fusion","--reverse",fit.parent/"reverse",
           "--index",fit.parent/"index"/"pilot.jsonl","--maps",fit.parent/"texture",
           "--output",target/"source_hold.json"]
    for offset in [0,8]:
        run = target/"replication" if offset else target
        index = run/"index"
        b = run/"baseline"
        yield ["build_visa","--split",split,"--mmad",qa,"--output",index,"--offset",offset]
        xy = ["--images",images,"--index",index/"pilot.jsonl"]
        previous = ["--previous",target/"index"/"pilot_hashes.json"] if offset else []
        yield ["check_visa_files",*xy,"--output",index/"pilot_hashes.json",*previous]
        for e in ("qwen35","texture"):
            yield ["fresh_export","--root",root,*xy,"--expert",e,"--output",run/e,
                   *(["--gate",fit] if e=="texture" else [])]
        data = [*model,*xy,"--mmad",qa]
        yield ["qwen_eval",*data,"--tasks","v0","reverse","--output",b,"--cache"]
        yield ["evaluate_budget",*xy,"--gate",gate,"--threads",a.threads,"--baseline",b,
               "--experts",run/"texture",run/"qwen35","--output",run/"budget","--fields"]
        replay = [*data,"--reuse",b,"--batch-edits",a.batch_edits]
        matched = ["matched_qa",*replay,"--maps",run/"qwen35"]
        for label,folder,stage in [
            ("matches","qwen35",[*matched,"--methods","match","wrong","opposite","shift","visual"]),
            ("fusion","texture",["fusion_eval",*replay,"--gate",gate,"--maps",run/"texture",
                                 "--methods","joint","shift","raw","rank","rank_shift","contrast"]),
            ("cross","qwen35",["fusion_eval",*replay,"--gate",gate,"--maps",run/"qwen35",
                               "--transfer-expert","--methods","joint","shift","raw","contrast"])
        ]:
            yield [*stage,"--tasks","v0","reverse","--output",run/label]
            yield ["paired_answers","--run",run/label,"--index",index/"pilot.jsonl",
                   "--maps",run/folder,"--output",run/(label+"_pairs.json")]
            if label=="fusion":
                yield ["order_control","--base",run/label,"--reverse",run/label,"--output",run/"order.json"]
        yield [*matched,"--methods","match","wrong","opposite","visual","--output",run/"attributes",
               "--tasks","mmad-ad","mmad-cls","mmad-desc","mmad-loc"]
        yield ["option_control","--run",run/"attributes","--output",run/"attributes.json"]
    yield ["fresh_metrics","--root",root,"--output",target/"all_maps","--experts","texture","qwen35"]


def commands(a):
    yield from plan(a,*locate(a.workspace))
