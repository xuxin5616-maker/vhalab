"""Verify selected RGB content, independent references and foreground at original resolution."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from build_visa import load_pilot


def read(root, path):
    path = (root/path).resolve(strict=True)
    if root.resolve() not in path.parents:
        raise ValueError("Image path outside root")
    with Image.open(path) as im:
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Unexpected EXIF orientation, review mask registration")
        rgb = im.convert("RGB")
        h = sha256(str(rgb.size).encode())
        h.update(rgb.tobytes())
        return h.hexdigest(), rgb.size


def audit(index, images):
    groups = load_pilot(index)
    seen, samples, refs, ratios, shapes = {}, [], [], [], Counter()
    for product, rows in sorted(groups.items()):
        reference = rows[0]["reference"]
        h, size = read(images, reference)
        if h in seen:
            raise ValueError("Support duplicated across images")
        seen[h] = reference
        refs.append(dict(product=product, reference=reference, sha256=h, size=size))
        for r in rows:
            h, size = read(images, r["image"])
            if h in seen:
                raise ValueError(f"Duplicate RGB content {seen[h]} vs {r['id']}")
            seen[h] = r["image"]
            shapes[str(size)] += 1
            frac = 0.
            if bool(r["mask"]) != bool(r["gt"]):
                raise ValueError("Missing GT or unexpected GT for normal query")
            if r["mask"]:
                path = (images/r["mask"]).resolve(strict=True)
                if images.resolve() not in path.parents:
                    raise ValueError("Mask path outside root")
                with Image.open(path) as m:
                    if m.size != size:
                        raise ValueError("GT and sample size mismatch")
                    fg = np.array(m) != 0
                    if fg.ndim == 3:
                        fg = fg[..., :3].any(-1)
                    frac = float(fg.mean())
                    if not 0 < frac < 1:
                        raise ValueError("Empty or saturated ground truth")
                    ratios.append(frac)
            samples.append(dict(id=r["id"], sha256=h, size=size, foreground=frac))
    report = dict(categories=len(groups), queries=len(samples), supports=len(refs),
                  unique_rgb=len(seen), masks=len(ratios), sizes=dict(shapes),
                  foreground_quantiles=dict(zip(("min", "median", "max"),
                                            np.quantile(ratios, [0, 0.5, 1]).tolist())))
    return dict(summary=report, support=refs, queries=samples)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("index", "images", "output"):
        cli.add_argument("--"+k, required=True, type=Path)
    cli.add_argument("--previous",type=Path,help="Check that only the same fixed normals were reused")
    args = cli.parse_args()
    details = audit(args.index, args.images)
    if args.previous:
        old = json.loads(args.previous.read_text(encoding="utf-8"))
        refs = lambda x:{v["product"]:v["sha256"] for v in x["support"]}
        if refs(old)!=refs(details):
            raise ValueError("Changed support cohort")
        for field in ("id","sha256"):
            if {r[field] for r in old["queries"]}.intersection(r[field] for r in details["queries"]):
                raise ValueError("Overlapping queries in prior and current cohorts")
        details["separation"] = dict(shared_queries=0,shared_supports=len(details["support"]),
                                     old_queries=len(old["queries"]))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(details, f, indent=2, allow_nan=False)
    print(json.dumps(details["summary"], indent=2))
