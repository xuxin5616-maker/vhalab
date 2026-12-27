"""Generate an independent, complete three-expert local dataset from RGB.

No earlier predictions are consumed by the regeneration steps. Compare the RGB
manifest to the earlier study only after auditing the new dataset.
"""
from a_results import file,latest,read
from build_visa import digest


def plan(a,siglip):
    run = a.output
    ds = run/"dataset"
    source = a.workspace/"data"/"datasets"/"MVTec-AD"
    runtime = ["--device",a.device,"--threads",a.threads]
    yield ["preflight","--device",a.device,"--output",run/"environment.json","--model",a.model]
    yield ["check_all"]
    yield ["local_annotations","--workspace",a.workspace,"--output",run]
    names = ["siglip","texture","qwen35"]
    for encoder,weights in zip(names,[siglip,None,a.model]):
        yield ["fresh_scores","--root",ds,"--source",source,*runtime,"--encoder",encoder,
               *(["--weights",weights] if weights else [])]
    yield ["fresh_audit","--root",ds,"--experts",*names]
    yield ["source_maps","--encoder","siglip","--dataset",source,"--weights",siglip,*runtime,
           "--calibration",ds/"heatmaps"/"siglip"/"complete.json","--output",run/"source_siglip"]
    yield ["fresh_metrics","--root",ds,"--output",run/"metrics","--experts",*names]
    yield ["fresh_gallery","--root",ds]
    yield ["fresh_audit","--root",ds,"--experts",*names,"--check-only"]


def commands(a):
    siglip = file(a.workspace,"data/checkpoints/siglip-so400m-patch14-384")
    if not all(file(siglip,k).is_file() for k in ("model.safetensors","config.json")):
        raise FileNotFoundError("Local SigLIP weights required")
    yield from plan(a,siglip)


def completed(owner):
    run = latest(owner,"multi")
    earlier = latest(owner,"rebuild")
    if not run or not earlier:
        raise ValueError("Need both completed rebuilds")
    a,b = (read(k,"dataset/checks.json") for k in (run,earlier))
    if (not a or not b or a["heatmaps"]!=12972 or a["photo_index_sha256"]!=b["photo_index_sha256"]
        or a["queries"]!=2162 or a["references"]!=12 or a["qa_pairs"]!=10617 or
        any(a["experts"][k]["map_count"]!=4324 for k in ("siglip","qwen35","texture"))):
        raise ValueError("Expected the same audited photographs and all three experts")
    for k in ("siglip","qwen35","texture"):
        if digest(file(run,"dataset/heatmaps/"+k+"/complete.json"))!=a["experts"][k]["complete_sha256"]:
            raise ValueError("Modified expert")
    return run
