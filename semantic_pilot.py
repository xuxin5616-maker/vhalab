"""Do score patches improve *defect discrimination* in frozen projected features?

Leave one product out. Within each source product, use split A for the residual
and its fixed RGB-only reader, split B for a separate unseen RGB-only reader.
Use the same scores and the same split across all methods. Neither reader is an LM.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from alignment import evidence
from build_pilot import PRODUCTS
from frozen_towers import Tower
from registration import register
from semantic import SemanticResidual, pixels, semantic_loss, unit_rms


METHODS = ("rgb", "heat", "add", "six", "joint", "conflict")


def discrimination(scores, positive):
    """Binary AUROC and non-interpolated AP, treating equal scores as ties."""
    if not torch.isfinite(scores).all() or scores.numel() != positive.numel():
        raise ValueError("Invalid score array")
    score, order = scores.flatten().cpu().sort(descending=True)
    y = positive.flatten().bool().cpu()[order].double()
    if not y.any() or y.all():
        raise ValueError("Both labels required")
    ends = torch.cat((score[1:] != score[:-1], torch.tensor([True])))
    tp, fp = y.cumsum(0)[ends], (1-y).cumsum(0)[ends]
    dt = tp.diff(prepend=torch.zeros(1))
    df = fp.diff(prepend=torch.zeros(1))
    ap = (dt*tp/(tp+fp)).sum()/tp[-1]
    auc = (df*(tp-0.5*dt)).sum()/(tp[-1]*fp[-1])
    return {"auc": float(auc), "ap": float(ap)}


def evaluate(scores, gt, labels, matched):
    # One product, all images. Discard ambiguous patch boundaries.
    keep = (gt >= 0.1) | (gt < 1e-6)
    region = discrimination(scores[keep], gt[keep] >= 0.1)
    flat = scores.flatten(1)
    image = flat.topk((flat.size(1)+99)//100, dim=1).values.mean(1)
    global_stats = discrimination(image, labels)
    pos, neg = matched
    margin = scores.flatten()[pos] - scores.flatten()[neg]
    paired = ((margin > 0).float() + 0.5*(margin == 0).float()).mean()
    return {"patch_ap": region["ap"], "patch_auc": region["auc"],
            "image_auc": global_stats["auc"], "matched_win": float(paired)}


def match_by_score(score, gt, tol=0.025):
    """One clean with-replacement nearest-score comparison per positive, same slot."""
    pack = gt.size(-1)
    s, y = score.flatten(), gt.flatten()
    pos, neg = [], []
    for slot in range(pack):
        p = torch.where(y[slot::pack] >= 0.1)[0]*pack+slot
        n = torch.where(y[slot::pack] < 1e-6)[0]*pack+slot
        n = n[s[n].argsort()]
        if not len(p) or not len(n):
            continue
        idx = torch.searchsorted(s[n], s[p]).clamp(max=len(n)-1)
        left, right = n[(idx-1).clamp_min(0)], n[idx]
        closest = torch.where((s[left]-s[p]).abs() < (s[right]-s[p]).abs(), left, right)
        keep = (s[closest]-s[p]).abs() <= tol
        pos.append(p[keep])
        neg.append(closest[keep])
    if not pos or sum(map(len, pos)) == 0:
        raise ValueError("No score-matched pairs. Report coverage before interpreting this metric")
    return torch.cat(pos), torch.cat(neg)


def load_pair(cache, net, product):
    parts = {}
    fingerprint = None
    for kind in (net.kind, "expert"):
        with safe_open(str(cache/(kind+"_"+product+".safetensors")), framework="pt") as f:
            meta = f.metadata()
            if meta["product"] != product or meta["part"] != kind or meta["version"] != "1":
                raise ValueError("Inconsistent feature cache")
            if fingerprint is not None and fingerprint != meta["rows"]:
                raise ValueError("Detector, GT and vision image order differ")
            fingerprint = meta["rows"]
            for key in f.keys():
                parts[key] = f.get_tensor(key)
    return parts


@dataclass
class Samples:
    x: torch.Tensor              # [image, group, patch, channel]
    full: torch.Tensor           # original score patch + valid area
    six: torch.Tensor            # statistics control
    gt: torch.Tensor             # area occupied by ground-truth defects
    labels: torch.Tensor
    product: torch.Tensor
    half: torch.Tensor
    z: torch.Tensor              # normalized RGB-only projected tokens

    @property
    def score(self):
        return self.full[..., :-1].mean(-1)


def layernorm(x):
    return F.layer_norm(x, (x.shape[-1],))


@torch.no_grad()
def data(net, cache, products, device, seed):
    all_x, all_h, all_six, all_gt, labels, products_ids, halves = ([] for _ in range(7))
    base = torch.empty(len(products)*40, net.count//net.pack, net.out)
    for i, product in enumerate(products):
        raw = load_pair(cache, net, product)
        x = raw["features"].reshape(40, -1, net.pack, 1152)
        if x.size(1)*net.pack != net.count:
            raise ValueError("Wrong grid")
        if not (raw["labels"][:20].sum() == 0 and raw["labels"][20:].sum() == 20):
            raise ValueError("Expected 20 good followed by 20 defective")
        full, six = [], []
        for h in raw["scores"]:
            # The stand-in emits cell values spanning the whole source image.
            view, valid = register(h, (448, 448), (384, 384))
            pix = pixels(view, valid, net.patch, net.group)
            desc, order = evidence(view, valid, net.patch, net.group)
            assert torch.equal(order, net.order.cpu())
            full.append(pix.reshape(-1, net.pack, net.patch**2+1))
            six.append(desc.reshape(-1, net.pack, 6))
        all_x.append(x)
        all_h.append(torch.stack(full))
        all_six.append(torch.stack(six))
        all_gt.append(raw["gt"].reshape(40, -1, net.pack))
        labels.append(raw["labels"])
        products_ids.append(torch.full((40,), i))
        # Stratify the two source halves by normal/defect. Each has ten of each.
        g = torch.Generator().manual_seed(seed+i)
        halves.append(torch.cat([torch.randperm(20, generator=g) >= 10 for _ in range(2)]))
        print("Projecting RGB", product, flush=True)
        for j, part in enumerate(x.split(2)):
            z = net.project(part.flatten(1, 2).to(device))
            # Store the RGB cache in FP32. No quantization relative to fused views.
            offset = i*40+2*j
            base[offset:offset+len(part)].copy_(layernorm(z).cpu())
    return Samples(*(torch.cat(items) for items in
                     (all_x, all_h, all_six, all_gt, labels, products_ids, halves)), base)


def contrast(features, y):
    """Contrast defect and clean regions within an image, then average over images.

    features is [images,groups,slots or 1,D]. There must be one GT per slot.
    For post-merge features each output slot has a different supervision mask.
    """
    pos = (y >= 0.1).float()
    clean = (y.amax(-1, keepdim=True) < 1e-6).float()
    good = (pos.sum(1) > 0) & (clean.sum(1) > 0)
    a = pos/pos.sum(1, keepdim=True).clamp_min(1)
    b = clean/clean.sum(1, keepdim=True).clamp_min(1)
    if features.shape[2] == 1:
        diff = torch.bmm((a-b).transpose(1, 2), features.squeeze(2))
    else:
        diff = ((a-b).unsqueeze(-1)*features).sum(1)
    return (diff*good[..., None]).sum(0)/good.sum(0).clamp_min(1)[..., None]


@dataclass
class Reader:
    weight: torch.Tensor
    bias: torch.Tensor

    def __call__(self, z):
        return F.linear(z.float(), self.weight, self.bias)

    def to(self, device):
        return Reader(self.weight.to(device), self.bias.to(device))


@torch.no_grad()
def make_reader(d, source, need_direction):
    """RGB-only concept vectors, fixed before any heatmap-dependent training."""
    z_dirs, x_dirs = [], []
    for category in d.product[source].unique():
        ids = torch.where(source & (d.product == category) & d.labels.bool())[0]
        if not len(ids):
            raise ValueError("No source positives")
        z_dirs.append(contrast(d.z[ids].unsqueeze(2), d.gt[ids]))
        if need_direction:
            x_dirs.append(contrast(layernorm(d.x[ids]), d.gt[ids]))
    axes = F.normalize(torch.stack(z_dirs).mean(0), dim=-1)
    if (axes.norm(dim=-1) < 0.99).any():
        raise ValueError("No labeled patches for a slot")
    # Calibration uses only clean images from the same source half as this reader.
    clean = d.z[source & ~d.labels.bool()].flatten(0, 1)
    scores = F.linear(clean, axes)
    mu, std = scores.mean(0), scores.std(0).clamp_min(1e-6)
    reader = Reader(axes/std[:, None], -mu/std-1.5)
    direction = unit_rms(torch.stack(x_dirs).mean((0, 1))) if need_direction else None
    return reader, direction


def rand(pool, size, rng):
    if not pool.numel():
        raise ValueError("Empty sampling stratum")
    return pool[torch.randint(len(pool), (size,), generator=rng)]


class Pairs:
    """Pick true and clean positions from the same product and same slot.

    For each pair use the exact same donor high and low map groups. This
    prevents both average score and fine map shape from resolving the pair.
    """
    def __init__(self, d, source):
        self.choices = {}
        pack = d.gt.shape[-1]
        score = d.score.flatten(0, 1)
        target = d.gt.flatten(0, 1)
        cats = d.product[:, None].expand(d.gt.shape[:2]).reshape(-1)
        keep = source[:, None].expand(d.gt.shape[:2]).reshape(-1)
        for product in d.product[source].unique():
            ok = keep & (cats == product)
            for slot in range(pack):
                pos = torch.where(ok & (target[:, slot] >= 0.1))[0]
                neg = torch.where(ok & (target.amax(-1) < 1e-6))[0]
                if not len(pos) or not len(neg):
                    continue
                # Random natural negatives plus high-scored clean regions.
                hard = neg[score[neg, slot].argsort(descending=True)[:max(1, len(neg)//10)]]
                sites = torch.where(ok)[0]
                sort = sites[score[sites, slot].argsort()]
                self.choices[(int(product), slot)] = (
                    pos, neg, hard, sort[-max(1, len(sort)//50):], sort[:max(1, len(sort)//5)])
        if not self.choices:
            raise ValueError("No valid defective and clean pairs")

    def draw(self, n, rng):
        keys = list(self.choices)
        batch = []
        for k in torch.randint(len(keys), (n,), generator=rng).tolist():
            key = keys[k]
            pos, neg, hard, high, low = self.choices[key]
            negs = hard if torch.rand((), generator=rng) < 0.5 else neg
            batch.append([int(rand(pool, 1, rng)) for pool in (pos, negs, high, low)] + [key[1]])
        return torch.tensor(batch).T.unbind()


def cases(indices, swapped=True):
    pos, neg, high, low, slot = indices
    sites, maps = [pos, neg], [pos, neg]
    if swapped:
        sites.extend([pos, neg, pos, neg])
        maps.extend([high, high, low, low])
    return torch.cat(sites), torch.cat(maps), slot.repeat(len(sites))


def selected(logits, slot, batch):
    return logits.gather(1, slot.to(logits.device)[:, None]).reshape(-1, batch)


def train(net, d, writer, reader, pairs, seed, steps, conflict, device, batch=12):
    """All gradients go through the actual frozen connector and fixed reader A."""
    x = d.x.flatten(0, 1)
    h = (d.six if writer.mode == "six" else d.full).flatten(0, 1)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(writer.parameters(), lr=0.003, weight_decay=0.01)
    reader = reader.to(device)
    for _ in range(steps):
        sites, maps, slot = cases(pairs.draw(batch, rng), conflict)
        fused = writer(x[sites].to(device), h[maps].to(device))
        z = layernorm(net.project_groups(fused)).squeeze(1)
        m = selected(reader(z), slot, batch)
        loss = semantic_loss(m[0], m[1], m[2::2], m[3::2]) if conflict else semantic_loss(m[0], m[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return writer.eval()


@torch.no_grad()
def projected(net, d, writer, readers, ids, device, shuffled=False):
    scores = []
    desc = d.six if writer.mode == "six" else d.full
    for batch_ids in ids.split(2):
        x = d.x[batch_ids].to(device)
        h = desc[batch_ids].to(device)
        if shuffled:
            h = h.roll(h.size(1)//2, dims=1)
        y = writer(x, h).flatten(1, 2)
        z = layernorm(net.project(y))
        scores.append(torch.stack([r(z) for r in readers]).cpu())
    return torch.cat(scores, dim=1)


@torch.no_grad()
def causal(net, d, writer, readers, pair_ids, device):
    sites, maps, slot = cases(pair_ids)
    h = (d.six if writer.mode == "six" else d.full).flatten(0, 1)
    batch = len(pair_ids[0])
    x = d.x.flatten(0, 1)
    zs = []
    for si, mi in zip(sites.split(160), maps.split(160)):
        ys = writer(x[si].to(device), h[mi].to(device))
        zs.append(layernorm(net.project_groups(ys)).squeeze(1))
    z = torch.cat(zs)
    baseline = d.z.flatten(0, 1)[sites[:2*batch]].to(device)
    stats = []
    for r in readers:
        a, b = selected(r(baseline), slot[:2*batch], batch)
        _, _, ph, nh, pl, nl = selected(r(z), slot, batch)
        interaction = (ph-pl)-(nh-nl)
        stats.append({"interaction": float(interaction.mean()),
                      "p_high_gain": float((ph-a).mean()), "n_high_gain": float((nh-b).mean()),
                      "p_low_gain": float((pl-a).mean()), "n_low_gain": float((nl-b).mean()),
                      "pair_high_win": float((ph > nh).float().mean()),
                      "pair_low_win": float((pl > nl).float().mean())})
    return stats


def run(net, d, products, modes, steps, seed, device, folder, targets=None):
    rows = []
    for i, product in enumerate(products):
        if targets is not None and product not in targets:
            continue
        test = d.product == i
        ids = torch.where(test)[0]
        fit_a, fit_b = ~test & ~d.half, ~test & d.half
        assert not (fit_a & fit_b).any() and not ((fit_a | fit_b) & test).any()
        a, direction = make_reader(d, fit_a, True)
        b, _ = make_reader(d, fit_b, False)
        readers = [a.to(device), b.to(device)]
        matched = match_by_score(d.score[test], d.gt[test])
        truth, labels = d.gt[test], d.labels[test]
        pairs = Pairs(d, fit_a)
        interventions = Pairs(d, test).draw(128, torch.Generator().manual_seed(seed+1000+i))
        expert = d.score[test]
        print("Testing", product, "score-matched patches", len(matched[0]), flush=True)

        def record(mode, which, score, controls=None):
            metrics = evaluate(score, truth, labels, matched)
            row = dict(product=product, mode=mode, reader=which,
                       positive_patches=int((truth >= 0.1).sum()), matched=len(matched[0]),
                       distinct_negatives=int(matched[1].unique().numel()), **metrics)
            if controls:
                row.update(controls)
            rows.append(row)
            if which != "A":
                print(product, which, mode, "AP=%.4f matched=%.4f image_auc=%.4f" %
                      (row["patch_ap"], row["matched_win"], row["image_auc"]), flush=True)

        record("expert", "-", expert)
        for which, reader in zip(("A", "B"), (a, b)):
            rgb_scores = reader(d.z[test])
            record("plain", which, rgb_scores)
            # Simple late score combination, without fitting the target.
            record("late", which, rgb_scores + torch.logit(expert, eps=1e-5))

        for mode in modes:
            torch.manual_seed(seed+i)
            kind = "joint" if mode == "conflict" else mode
            writer = SemanticResidual(direction, net.patch, kind).to(device)
            train(net, d, writer, a, pairs, seed+100+i, steps, mode == "conflict", device)
            controls = causal(net, d, writer, readers, interventions, device)
            natural = projected(net, d, writer, readers, ids, device)
            for which, score, info in zip(("A", "B"), natural, controls):
                record(mode, which, score, info)
            if mode in ("joint", "conflict"):
                wrong = projected(net, d, writer, readers, ids, device, True)
                for which, score in zip(("A", "B"), wrong):
                    record(mode+"_shift", which, score)
            save_file({k: v.detach().cpu().contiguous() for k, v in writer.state_dict().items()},
                      str(folder/(product+"_"+mode+".safetensors")),
                      metadata={"architecture": net.kind, "held_out": product, "mode": kind,
                                "patch": str(net.patch), "budget": str(writer.budget), "rank": "32"})
        with (folder/(product+".json")).open("x", encoding="utf-8") as f:
            json.dump([r for r in rows if r["product"] == product], f, allow_nan=False, indent=2)

    macro = []
    metrics = ("image_auc", "patch_auc", "patch_ap", "matched_win", "interaction", "p_high_gain",
               "n_high_gain", "p_low_gain", "n_low_gain", "pair_high_win", "pair_low_win")
    for mode, which in sorted(set((v["mode"], v["reader"]) for v in rows)):
        subset = [r for r in rows if (r["mode"], r["reader"]) == (mode, which)]
        macro.append(dict(mode=mode, reader=which, n=len(subset),
                          **{k: mean(r[k] for r in subset) for k in metrics if k in subset[0]}))
    out = dict(tower=net.kind, seed=seed, steps=steps, products=list(products),
               device=device, torch=str(torch.__version__), rows=rows, macro=macro)
    with (folder/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False, indent=2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tower", choices=["onevision", "qwen35"], required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New experiment directory")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--modes", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--products", nargs="+", choices=PRODUCTS, default=PRODUCTS)
    p.add_argument("--targets", nargs="+", choices=PRODUCTS, help="Optional subset of held-out folds")
    args = p.parse_args()
    if args.steps < 1 or args.threads < 1 or not 2 <= len(set(args.products)) == len(args.products):
        p.error("Use positive steps and threads and at least two distinct products")
    if args.targets and not set(args.targets).issubset(args.products):
        p.error("All targets must occur in --products")
    if len(set(args.modes)) != len(args.modes):
        p.error("Duplicate modes")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    net = Tower(args.tower, args.model, connector_only=True).to(args.device)
    if args.output.exists():
        p.error("Choose a new output directory")
    samples = data(net, args.cache, args.products, args.device, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    run(net, samples, args.products, args.modes, args.steps, args.seed, args.device, args.output, args.targets)


if __name__ == "__main__":
    main()
