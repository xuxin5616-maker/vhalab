"""Select held-out MVTec products for a completely offline cross-product test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


TARGETS = ("cable","capsule","grid","leather","metal_nut","pill","screw","toothbrush",
           "transistor","wood","zipper")


def choose(root, count=8):
    def ordered(paths):
        def key(path):
            name = path.relative_to(root).as_posix()
            return sha256(("split-91/"+name).encode()).hexdigest()
        return sorted(paths,key=key)
    records = []
    if count<2:
        raise ValueError("At least two queries per label")
    for product in TARGETS:
        path = root/product
        normal = ordered((path/"train"/"good").glob("*.png"))
        clean = ordered((path/"test"/"good").glob("*.png"))
        bad = ordered(p for p in (path/"test").glob("*/*.png") if p.parent.name!="good")
        if not normal or min(len(bad),len(clean))<count:
            raise ValueError("Incomplete MVTec split "+product)
        ref = normal[0].relative_to(root).as_posix()
        for image in ordered(clean[:count]+bad[:count]):
            y = image.parent.name!="good"
            mask = path/"ground_truth"/image.parent.name/(image.stem+"_mask.png") if y else None
            if y and not mask.is_file():
                raise FileNotFoundError(mask)
            rel = image.relative_to(root).as_posix()
            records.append(dict(id="MVTec/"+rel,product=product,image=rel,gt=int(y),flags=[],
                                mask=mask.relative_to(root).as_posix() if mask else None,
                                reference=ref))
    return records


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    records = choose(a.images.resolve())
    a.output.mkdir(exist_ok=False,parents=True)
    with (a.output/"pilot.jsonl").open("x",encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r)+"\n")
    print("MVTec held-out products",len(TARGETS),"queries",len(records),flush=True)
