"""Choose support draws independently of a fixed, already selected query set."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from build_visa import stable


def draws(index, seeds):
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Specify distinct seeds")
    bank, queries, fixed = defaultdict(list), set(), defaultdict(set)
    with (index/"references.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["gt"] != 0 or "/train/good/" not in r["id"]:
                raise ValueError("Reference pool is not normal training only")
            bank[r["product"]].append(r)
    with (index/"pilot.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries.add(r["image"])
            fixed[r["product"]].add(r["reference"])
    out = []
    for product, pool in sorted(bank.items()):
        chosen = set()
        for seed in seeds:
            eligible = [r for r in pool if r["image"] not in chosen]
            rec = min(eligible, key=lambda r:stable(seed, "support/"+r["id"]))
            if rec["image"] in queries:
                raise ValueError("Query/support overlap")
            if seed == seeds[0] and fixed[product] != {rec["image"]}:
                raise ValueError("First seed must recover the fixed pilot support")
            chosen.add(rec["image"])
            out.append(dict(product=product, seed=seed, id=rec["id"], reference=rec["image"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[91,173,347,521,701])
    args = p.parse_args()
    records = draws(args.index, args.seeds)
    with args.output.open("x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r)+"\n")
    print(len(records), "reference selections, not a multi-shot support pool")
