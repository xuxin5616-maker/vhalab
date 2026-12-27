"""Collect the pinned VisA test photos plus independent normal supports.

Only relative paths listed by the official CSV are read. No old map folder,
prediction or model file is an input. Never change an existing source file.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from build_visa import collect, digest, relative
from prepare_public import DS, PIN, VI, asset


def prepare(root, split, annotations, old_images=None, download=False, threads=3):
    if not 1 <= threads <= 5:
        raise ValueError("Expected 1-5 download threads")
    root = root.resolve()
    if old_images is not None and (root == old_images.resolve() or old_images.resolve() in root.parents):
        raise ValueError("Choose a new destination outside the original images")
    for name, path in (("1cls.csv", split), ("mmad.json", annotations)):
        if digest(path) != PIN[name][1]:
            raise ValueError("Unexpected metadata version")
    rows, report = collect(split, annotations)
    expected = {r[k] for r in rows["queries"] for k in ("image","reference","mask") if r.get(k)}
    expected.add("LICENSE-DATASET")
    if report["test"] != 2162 or len(expected) != 3375:
        raise ValueError("Unexpected split")
    root.mkdir(exist_ok=True, parents=True)
    base = DS+"imaadd05/visa-anomaly-detection/resolve/"+VI+"/"

    def collect_image(name):
        rel = relative(name)
        path = (root/rel).resolve()
        if root not in path.parents or not (rel.endswith((".png",".JPG")) or rel=="LICENSE-DATASET"):
            raise ValueError("Invalid asset path")
        old = (old_images/rel).resolve() if old_images else None
        if old and old_images.resolve() not in old.parents:
            raise ValueError("Source path escapes data folder")
        if old and old.is_file():
            raw = old.read_bytes()
            if path.exists():
                if path.read_bytes()!=raw:
                    raise ValueError("Mismatched existing destination")
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("xb") as f:
                    f.write(raw)
        asset(root,rel,base+rel,not download)
        return rel, digest(path)

    hashes, failures = {}, {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        todo = {pool.submit(collect_image,k):k for k in sorted(expected)}
        for i, future in enumerate(as_completed(todo),1):
            try:
                name, fingerprint = future.result()
                hashes[name] = fingerprint
            except Exception as exc:
                failures[todo[future]] = type(exc).__name__
                if len(failures)<=5:
                    print("Failed",todo[future],type(exc).__name__,flush=True)
            if i%100==0:
                print(i,"of",len(todo),"verified",len(hashes),"errors",len(failures),flush=True)
    if failures:
        raise RuntimeError(str(len(failures))+" incomplete assets. Retry the same source collection to fill missing files.")
    index = root/"files.json"
    meta = dict(sha=VI,files=hashes,split_sha256=digest(split),annotation_sha256=digest(annotations))
    if index.exists():
        if json.loads(index.read_text(encoding="utf-8"))!=meta:
            raise ValueError("Input collection has changed")
    else:
        with index.open("x",encoding="utf-8") as f:
            json.dump(meta,f,ensure_ascii=False,indent=1,sort_keys=True)
    print("Verified",len(hashes),"raw files including license",flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--split",required=True,type=Path)
    p.add_argument("--mmad",required=True,type=Path)
    p.add_argument("--existing",type=Path)
    p.add_argument("--download",action="store_true")
    p.add_argument("--threads",type=int,default=3)
    a = p.parse_args()
    prepare(a.output,a.split,a.mmad,a.existing,a.download,a.threads)
