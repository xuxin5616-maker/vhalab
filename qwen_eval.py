"""Replay independent VisA detection and MMAD questions through a local Qwen3.5.

Results record all choice logits, forced choice and unrestricted first-token
validity. No answers, metadata or earlier MMAD questions enter the next prompt.
"""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from qwen_language import Qwen, View, read_rgb, triad
from visa_experts import fingerprint, load_pilot


MMAD_TASKS = {"mmad-ad":"Anomaly Detection","mmad-loc":"Defect Localization",
              "mmad-cls":"Defect Classification","mmad-desc":"Defect Description",
              "mmad-analysis":"Defect Analysis","mmad-object":"Object Classification"}


def select(rows, per_label=None):
    if per_label is None:
        return list(range(len(rows)))
    if per_label < 1:
        raise ValueError("Positive count per label required")
    cnt, selected = Counter(), []
    for i, row in enumerate(rows):
        y = row["gt"]
        if cnt[y] < per_label:
            cnt[y] += 1
            selected.append(i)
    if cnt != Counter({0:per_label, 1:per_label}):
        raise ValueError("Insufficient samples in a product")
    return selected


def answerable(item, shots):
    opts = item["Options"]
    keys = sorted(opts.keys())
    if not (2 <= len(keys) <= 6 and item["Answer"] in keys and "".join(keys) == "ABCDEF"[:len(keys)]):
        raise ValueError("Expected contiguous capital letter options")
    lead = ("The second image is an acceptable reference. Answer for the first image.\n"
            if shots else "")
    text = lead+item["Question"]+"\n"+"\n".join(k+". "+opts[k] for k in keys)
    text += "\nAnswer with the option's letter from the given choices directly."
    yes = [k for k in keys if opts[k].strip().lower().rstrip(".") == "yes"]
    no = [k for k in keys if opts[k].strip().lower().rstrip(".") == "no"]
    binary = (yes[0], no[0]) if len(yes) == len(no) == 1 and item["type"]=="Anomaly Detection" else None
    return text, "".join(keys), item["Answer"], binary


def questions(row, shots, tasks, annotations):
    for task in tasks:
        if task in ("v0", "reverse"):
            reverse = task == "reverse"
            yes, no = ("B", "A") if reverse else ("A", "B")
            yield (task, -1, triad(row["product"], shots, reverse), "AB",
                   yes if row["gt"] else no, (yes, no))
        else:
            for qi, item in enumerate(annotations[row["id"]]["conversation"]):
                if task=="mmad" or item["type"]==MMAD_TASKS[task]:
                    yield ("mmad/"+item["type"], qi, *answerable(item, shots))


def dump_view(view, path, model):
    meta = {"grid":json.dumps(view.grid), "max_pixels":str(model.max_pixels)}
    save_file({"x":view.before.detach().contiguous().cpu(), "z":view.after.detach().contiguous().cpu()},
              str(path), metadata=meta)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_view(path, model):
    with safe_open(str(path), framework="pt") as f:
        grid = tuple(json.loads(f.metadata()["grid"]))
        if int(f.metadata()["max_pixels"])!=model.max_pixels:
            raise ValueError("Cached RGB resolution changed")
        x = f.get_tensor("x")
        z = f.get_tensor("z")
    n = grid[1]*grid[2]
    if (grid[0]!=1 or x.shape!=(n,model.width) or z.shape!=(n//4,model.out)
            or x.dtype!=model.model.model.visual.dtype):
        raise ValueError("Cached tower does not match loaded model")
    return View(x.to(model.device),z.to(model.device),grid)


def read_baseline(path, config):
    if path is None:
        return {}
    base = json.loads((path/"config.json").read_text(encoding="utf-8"))
    if base.get("pair_native",False)!=config.get("pair_native",False):
        raise ValueError("Paired RGB caches must use the same encoding convention")
    if any(base[k]!=config[k] for k in ("model_config_sha256","index_sha256","version")):
        raise ValueError("Cached model, runtime or ordered index differs")
    if any(base["query_order"][p]!=k for p,k in config["query_order"].items()):
        raise ValueError("Cached sample order differs")
    for key in ("model","images","pixels","device","mmad"):
        if key=="mmad" and not any(t.startswith("mmad") for t in config["args"]["tasks"]):
            continue
        if str(base["args"][key])!=str(config["args"][key]):
            raise ValueError("Baseline was recorded with a different "+key)
    if not base["args"]["cache"]:
        raise ValueError("Use --cache on original baseline")
    expected = json.loads((path/"complete.json").read_text(encoding="utf-8"))["records"]
    items = {}
    with (path/"predictions.jsonl").open(encoding="utf-8") as f:
        raw = list(map(json.loads, f))
    if len(raw)!=expected:
        raise ValueError("Incomplete baseline")
    for r in raw:
        if r["method"]=="rgb":
            items[(r["id"],r["shots"],r["task"],r["qi"])] = r
    return items


def variation_scores(model, ctx, edits, options, batch_size, check):
    """Verify numerical replay on the first real intervention of each shot mode."""
    methods = [key for key,z in edits.items() if z is not None]
    out = {}
    if batch_size<1:
        raise ValueError("Positive edit batch required")
    for start in range(0,len(methods),batch_size):
        keys = methods[start:start+batch_size]
        xs = [edits[k] for k in keys]
        logits = model.forward_variants(ctx,xs)
        if len(keys)>1 and "batch_relative_error" not in check:
            independent = torch.stack([model.forward(ctx,x) for x in xs])
            err = (independent-logits).norm(dim=1)/independent.norm(dim=1).clamp_min(1e-7)
            letter_ids = [model.letters[k] for k in options]
            a,b = independent[:,letter_ids],logits[:,letter_ids]
            check.update(batch_relative_error=float(err.max()),batch_option_error=float((a-b).abs().max()),
                         batch_equal_choices=bool(torch.equal(a.argmax(1),b.argmax(1))),batch_n=len(keys))
            tol = 2e-4 if ctx.embeddings.dtype==torch.float32 else .035
            if err.max()>tol or not check["batch_equal_choices"]:
                raise ValueError(f"Batched evaluation differs from individual evaluation. Use --batch-edits 1. {check}")
            print("Verified intervention batch",check,flush=True)
        for key,row in zip(keys,logits):
            out[key] = model.score(row,options)
    return out


def check_deadline(until):
    """A finite evaluation may stop early. Never mark a partial run complete."""
    if until is not None:
        end = datetime.fromisoformat(until)
        if end.tzinfo is None:
            raise ValueError("Include an explicit UTC offset in --until")
        if time()>=end.timestamp():
            raise TimeoutError("Evaluation window closed")


@torch.no_grad()
def evaluate(args, variants=None):
    """variants(product, rows, index, view, ref_or_none, qwen) yields (name, query_embedding)."""
    until = getattr(args,"until",None)
    check_deadline(until)
    torch.set_num_threads(args.threads)
    groups = load_pilot(args.index)
    if args.products:
        groups = {p:groups[p] for p in args.products}
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.shots)) != len(args.shots):
        raise ValueError("Repeated task or shot count")
    if "mmad" in args.tasks and len([k for k in args.tasks if k.startswith("mmad")]) > 1:
        raise ValueError("mmad already contains all MMAD tasks")
    ann = {}
    if any(t.startswith("mmad") for t in args.tasks):
        if not args.mmad:
            raise ValueError("Pass --mmad with the indexed MMAD annotation")
        audit = args.index.parent/"audit.json"
        if audit.is_file() and json.loads(audit.read_text(encoding="utf-8"))["annotation_sha256"] != digest(args.mmad):
            raise ValueError("Wrong MMAD version")
        ann = json.loads(args.mmad.read_text(encoding="utf-8-sig"))
    if args.output.exists():
        raise FileExistsError("New output folder required")
    start = perf_counter()
    model = Qwen(args.model, args.device, args.pixels)
    config = dict(args=vars(args), pair_native=model.pair_native, model_config_sha256=digest(args.model/"config.json"),
                  version=torch.__version__, query_order={p:fingerprint(rows) for p,rows in groups.items()},
                  index_sha256=digest(args.index))
    baseline = read_baseline(args.reuse, config)
    def view_from_image(image, name):
        if args.reuse is not None:
            return load_view(args.reuse/"views"/name,model)
        return model.encode(image)
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output/"config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    cache = args.output/"views"
    if args.cache:
        cache.mkdir()
    print("Loaded", args.model.name, model.width, model.out, flush=True)
    checked, count, seen = {}, 0, 0
    with (args.output/"predictions.jsonl").open("x", encoding="utf-8") as f:
        for product, rows in sorted(groups.items()):
            ref_im, ref = None, None
            if 1 in args.shots:
                ref_im = read_rgb(args.images/rows[0]["reference"])
                ref = view_from_image(ref_im, product+"_support.safetensors")
                if args.cache:
                    dump_view(ref, cache/(product+"_support.safetensors"), model)
            for i in select(rows, args.per_label):
                check_deadline(until)
                row = rows[i]
                image = read_rgb(args.images/row["image"])
                query = view_from_image(image,product+"_"+str(i)+".safetensors")
                if args.cache:
                    dump_view(query, cache/(product+"_"+str(i)+".safetensors"), model)
                for shots in args.shots:
                    images = [image, ref_im] if shots else [image]
                    views = [query, ref] if shots else [query]
                    if shots and model.pair_native:
                        # Use joint processor + tower for both, with per-image attention boundaries.
                        pair = model.inputs(images,triad(product,shots))
                        views = model.encode_group(pair.pixel_values,pair.image_grid_thw)
                    active_query = views[0]
                    active_ref = views[1] if shots else None
                    edits = {"rgb":None}
                    if variants is not None:
                        for key, edit in variants(product, rows, i, active_query, active_ref, model):
                            if key in edits:
                                raise ValueError("Duplicate method name")
                            edits[key] = edit
                    for task, qi, question, options, answer, pair in questions(row, shots, args.tasks, ann):
                        check_deadline(until)
                        batch = model.inputs(images, question)
                        ctx = model.context(batch, views)
                        if shots not in checked:
                            checked[shots] = model.reference_check(batch, ctx, active_query, active_ref)
                            print("Replay verified", shots, checked[shots], flush=True)
                        computed = variation_scores(model,ctx,edits,options,args.batch_edits,checked[shots])
                        for method, z in edits.items():
                            entry = baseline.get((row["id"],shots,task,qi)) if method=="rgb" else None
                            if method in computed:
                                info = computed[method]
                            elif entry is None:
                                info = model.score(model.forward(ctx, z), options)
                            else:
                                if (entry["gt"]!=row["gt"] or entry["target"]!=answer or
                                        entry["image_grid"]!=list(query.grid) or set(entry["logits"])!=set(options)):
                                    raise ValueError("Cached prediction corresponds to another question")
                                info = {k:entry[k] for k in ("choice","logits","option_mass","top1")}
                            score = info["logits"]
                            margin = None if not pair else score[pair[0]]-score[pair[1]]
                            record = dict(id=row["id"], product=product, gt=row["gt"], task=task,
                                          qi=qi, method=method, shots=shots, image_grid=query.grid,
                                          correct=info["choice"]==answer, target=answer, margin=margin,
                                          yes=pair[0] if pair else None, no=pair[1] if pair else None, **info)
                            f.write(json.dumps(record, allow_nan=False)+"\n")
                            count += 1
                seen += 1
                f.flush()
                if seen % 4 == 0:
                    print(product, seen, "queries", count, "records", round(perf_counter()-start, 1), "s", flush=True)
    report = dict(queries=seen, records=count, replay=checked, elapsed=perf_counter()-start)
    (args.output/"complete.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)
    from qa_metrics import summarize
    summarize(args.output)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "images", "index", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--mmad", type=Path)
    p.add_argument("--until",help="Optional ISO 8601 end time with offset, checked before each prompt")
    p.add_argument("--shots", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    p.add_argument("--tasks", nargs="+", choices=["v0", "reverse", *MMAD_TASKS, "mmad"],
                   default=["v0"])
    p.add_argument("--per-label", type=int, help="For each product, take the first n queries of each label")
    p.add_argument("--products", nargs="+")
    p.add_argument("--pixels", type=int, default=384*384)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--batch-edits",type=int,default=1,help="Concurrent edits of one prompt, verified against individual forwards")
    p.add_argument("--reuse",type=Path,help="Optional complete baseline with cached views")
    return p


if __name__ == "__main__":
    evaluate(parser().parse_args())
