"""Find read-only VisA inputs and organize the independent dataset build."""
from pathlib import Path

from build_visa import digest
from prepare_public import PIN,asset


def find_native(owner):
    base = owner/"data"/"datasets"
    photos = base/"VisA"
    qa = base/"MMAD"
    paths = dict(images=photos,mvtec=base/"MVTec-AD",mmad=qa,
                 split_candidates=[photos/"split_csv"/"1cls.csv",photos/"1cls.csv",
                                   photos/"split_csv"/"1cls"/"1cls.csv",qa/"VisA"/"split_csv"/"1cls.csv"],
                 qa_candidates=[qa/"mmad.json",qa/"MMAD"/"mmad.json",qa/"dataset"/"MMAD"/"mmad.json",
                                qa/"dataset"/"mmad.json"])
    for value in paths.values():
        for path in (value if isinstance(value,list) else [value]):
            if owner.resolve() not in path.resolve().parents:
                raise ValueError("Input path resolves outside the project owner's work area")
    return paths


def describe(owner):
    info = find_native(owner)
    return {"images":(info["images"]/"candle"/"Data"/"Images").is_dir(),
            "masks":(info["images"]/"candle"/"Data"/"Masks").is_dir(),
            "calibration":(info["mvtec"]/"bottle"/"train"/"good").is_dir(),
            "available_metadata":[str(p.relative_to(owner)) for p in info["split_candidates"]+
                                  info["qa_candidates"] if p.is_file()]}


def official(name,candidates,output,download):
    url,checksum = PIN[name]
    for item in candidates:
        if item.is_file() and digest(item)==checksum:
            return item
    if not download:
        raise FileNotFoundError("Need the pinned public "+name+" or permission to fetch public metadata")
    asset(output,name,url,False,checksum)
    return output/name


def run(owner,output,download):
    from fresh_index import prepare
    paths = find_native(owner)
    print(describe(owner),flush=True)
    if not (paths["images"]/"candle"/"Data"/"Images").is_dir():
        raise FileNotFoundError("Expected original VisA/<category>/Data/Images tree")
    metadata = output/"metadata"
    if metadata.exists():
        raise FileExistsError("Choose a new output folder")
    split = official("1cls.csv",paths["split_candidates"],metadata,download)
    qa = official("mmad.json",paths["qa_candidates"],metadata,download)
    prepare(split,qa,paths["images"],output/"dataset")


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--download-metadata",action="store_true")
    a = p.parse_args()
    owner = a.workspace.resolve()
    if owner not in a.output.resolve().parents:
        raise ValueError("Use the assigned workspace")
    run(owner,a.output,a.download_metadata)
