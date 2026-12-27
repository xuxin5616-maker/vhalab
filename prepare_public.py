"""Optional, opt-in acquisition of the fixed research subset. Standard library only.

Review the upstream terms first, including MVTec AD CC BY-NC-SA 4.0 and VisA
CC BY 4.0. There is no network in --offline mode. Never fetch model code or
execute serialized pickle weights. Existing mismatched assets cause an error.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen

from build_visa import collect, relative


MV = "c75b39616f84db43677bcc8228caaafaf5096d7f"
VI = "912ae1aa35ac0791e64524a42342850af1605363"
DS = "https://huggingface.co/datasets/"
DINO = "https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/"
RN = "https://huggingface.co/timm/resnet18.a1_in1k/resolve/491b427b45c94c7fb0e78b5474cc919aff584bbf/"
CSV = "https://raw.githubusercontent.com/amazon-science/spot-diff/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv"
QA = "https://raw.githubusercontent.com/jam-cc/MMAD/49db95b39b49acd344c7b915d0b422b09d303102/dataset/MMAD/mmad.json"

PIN = {
    "1cls.csv":(CSV,"a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"),
    "mmad.json":(QA,"c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"),
    "dinov2_s/config.json":(DINO+"config.json","1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"),
    "dinov2_s/preprocessor_config.json":(DINO+"preprocessor_config.json","14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"),
    "dinov2_s/model.safetensors":(DINO+"model.safetensors","ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
    "resnet18/config.json":(RN+"config.json","a15887d36094642dbffa237f2c7b66101d7f8ab704c45981b9fafb107cd99d28"),
    "resnet18/model.safetensors":(RN+"model.safetensors","80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"),
}


def fetch(url,limit):
    for retry in range(4):
        try:
            request = Request(url,headers={"User-Agent":"urllib local-vision-eval"})
            with urlopen(request,timeout=100) as stream:
                data = stream.read(limit+1)
                if stream.status!=200 or not 0<len(data)<=limit:
                    raise ValueError("Invalid public response")
                return data
        except OSError as exc:
            if retry==3:
                raise RuntimeError("Cannot fetch public file "+url.split("/")[-1]) from None
            time.sleep(30 if getattr(exc,"code",None)==429 else 2**retry)


def asset(root,name,url,offline,checksum=None):
    path = (root/relative(name)).resolve()
    if root.resolve() not in path.parents:
        raise ValueError("Destination outside selected data folder")
    new = not path.exists()
    if new and offline:
        raise FileNotFoundError(path)
    data = fetch(url,100_000_000 if checksum else 8_000_000) if new else path.read_bytes()
    if checksum and sha256(data).hexdigest()!=checksum:
        raise ValueError("Digest mismatch for "+name)
    if name.lower().endswith(".png") and not (data.startswith(b"\x89PNG") and data.endswith(b"IEND\xaeB`\x82")):
        raise ValueError("Invalid PNG "+name)
    if name.lower().endswith(".jpg") and not (data.startswith(b"\xff\xd8") and b"\xff\xd9" in data[-4096:]):
        raise ValueError("Invalid JPEG "+name)
    if new:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def source_subset(paths):
    available = set(paths)
    rows = []
    for p in ("bottle","hazelnut","carpet","tile"):
        def choose(prefix,n):
            choices = sorted(v for v in available if v.startswith(p+"/"+prefix+"/") and v.endswith(".png"))
            return random.Random("pilot-91/"+p+"/"+prefix).sample(choices,n)
        for i,name in enumerate(choose("train/good",20)):
            rows.append(dict(category=p,image=name,mask=None,role="bank" if i<16 else "calibration"))
        for name in choose("test/good",20):
            rows.append(dict(category=p,image=name,mask=None,role="example"))
        kinds = sorted({v.split("/")[2] for v in available if v.startswith(p+"/test/") and v.endswith(".png")}-{"good"})
        for j,kind in enumerate(kinds):
            for name in choose("test/"+kind,20//len(kinds)+int(j<20%len(kinds))):
                mask = name.replace("/test/","/ground_truth/").replace(".png","_mask.png")
                if mask not in available:
                    raise ValueError("No paired mask in MVTec AD")
                rows.append(dict(category=p,image=name,mask=mask,role="example"))
    if len(rows)!=240:
        raise ValueError("Unexpected MVTec cohort")
    return rows


def main(root,offline,offset=0):
    root = root.resolve()
    if not offline:
        root.mkdir(exist_ok=True,parents=True)
    for key,(url,checksum) in PIN.items():
        asset(root,key,url,offline,checksum)
    split,audit = collect(root/"1cls.csv",root/"mmad.json",offset=offset)
    if audit["pilot"]!=192 or len(audit["blocked"])!=1:
        raise ValueError("Unexpected VisA cohort")
    vis = {r[k] for r in split["pilot"] for k in ("image","mask","reference") if r.get(k)}
    # Same independent draws as reference_draws.py. Only one may be used per run.
    from build_visa import stable
    for product in audit["categories"]:
        pool = [r for r in split["references"] if r["product"]==product]
        for seed in (91,173,347,521,701):
            winner = min(pool,key=lambda r:stable(seed,"support/"+r["id"]))
            vis.add(winner["image"])
            pool.remove(winner)
    if len(vis)!=348:
        raise ValueError("Unexpected number of VisA assets")
    manifest = root/"mvtec_research"/"manifest.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    elif offline:
        raise FileNotFoundError(manifest)
    else:
        listing = json.loads(fetch("https://huggingface.co/api/datasets/foersben/mvtec-ad/revision/"+MV,6_000_000))
        if listing["sha"]!=MV:
            raise ValueError("MVTec revision changed")
        rows = source_subset([o["rfilename"] for o in listing["siblings"]])
        if root not in manifest.resolve().parents:
            raise ValueError("Manifest outside data folder")
        manifest.parent.mkdir(parents=True,exist_ok=True)
        with manifest.open("x",encoding="utf-8") as f:
            json.dump(rows,f,indent=1)
    source = {r[k] for r in rows for k in ("image","mask") if r.get(k)}
    if len(source)!=320 or any(name.split("/")[0] not in ("bottle","hazelnut","carpet","tile") for name in source):
        raise ValueError("Invalid source files")
    jobs = []
    for folder,base,paths in (
        ("visa_data",DS+"imaadd05/visa-anomaly-detection/resolve/"+VI+"/",vis|{"LICENSE-DATASET"}),
        ("mvtec_research",DS+"foersben/mvtec-ad/resolve/"+MV+"/",source|{"license.txt"})):
        jobs.extend((folder+"/"+relative(k),base+relative(k)) for k in sorted(paths))
    with ThreadPoolExecutor(max_workers=3) as pool:
        running = [pool.submit(asset,root,name,url,offline) for name,url in jobs]
        for i,future in enumerate(running,1):
            future.result()
            if i%100==0:
                print("Checked",i,"assets",flush=True)
    print("Checked",len(jobs),"dataset assets and",len(PIN),"pinned files")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--offset",type=int,default=0,help="Use the same offset as build_visa.py")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download",action="store_true",help="Fetch research subset from official metadata and public mirrors")
    mode.add_argument("--offline",action="store_true",help="Verify the existing local subset")
    args = parser.parse_args()
    main(args.data,args.offline,args.offset)
