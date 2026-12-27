"""Check the scientific contents of already-installed VisA and MMAD files.

Pure local parsing. Tolerate line endings and JSON formatting. The VisA split
and every question, option, answer and type used in the experiment are pinned.
"""
import csv
import hashlib
import json
from pathlib import Path

from build_visa import digest, unique_keys
from native_index import find_native
from prepare_public import PIN


SPLIT = "2f54132f70c0686f4b3f67c6146df331721db8b14cb48190d08d9d95745d9135"
QUESTIONS = "ee123ee40ab924c0a362e50bb395cbc0d7c4fddaa95788801991cdd35aa8869b"
VISA = "a217ce67cab51d0264dd53a738f2a8847d18f7e6079aba9286a7946d636ebc1f"


def signature(value):
    content = json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return hashlib.sha256(content.encode("utf8")).hexdigest()


def table(path):
    columns = ("object","split","label","image","mask")
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or len(set(reader.fieldnames))!=len(reader.fieldnames):
            raise ValueError("Missing or duplicate headers")
        values = sorted(tuple(r[c] for c in columns) for r in reader)
    return dict(rows=len(values),content=signature(values))


def annotations(path):
    with path.open(encoding="utf-8-sig") as f:
        subset = {k:v for k,v in json.load(f,object_pairs_hook=unique_keys).items() if k.startswith("VisA/")}
    return dict(rows=len(subset),full_content=signature(subset),
                content=signature({k:v["conversation"] for k,v in subset.items()}))


def pick(name,paths,verbose=True):
    split = name=="1cls.csv"
    if not split and name!="mmad.json":
        raise ValueError("Unexpected metadata file")
    expected = SPLIT if split else QUESTIONS
    for path in paths:
        if not path.is_file():
            continue
        try:
            result = table(path) if split else annotations(path)
        except (ValueError,KeyError,TypeError,AttributeError,UnicodeError,csv.Error) as exc:
            if verbose:
                print(name,"invalid",type(exc).__name__,flush=True)
            continue
        raw = digest(path)
        result.update(sha256=raw,exact=raw==PIN[name][1],matched=result["content"]==expected)
        if not split:
            result.update(same_templates=result["full_content"]==VISA)
        if verbose:
            print(name,result["rows"],"data",result["content"][:16],"matches",result["matched"],
                  "raw",result["exact"],"all VisA fields",result.get("same_templates","-"),flush=True)
        if result["matched"]:
            return path,result
    raise ValueError("No offline file matches the official contents for "+name)


def inputs(owner,verbose=True):
    paths = find_native(owner)
    split,cs = pick("1cls.csv",paths["split_candidates"],verbose)
    qa,js = pick("mmad.json",paths["qa_candidates"],verbose)
    return split,qa,dict(split=cs,mmad=js)


def prepare_local(owner,output):
    from fresh_index import prepare,write_json
    split,qa,audit = inputs(owner)
    write_json(output/"local_metadata.json",audit)
    prepare(split,qa,find_native(owner)["images"],output/"dataset")
    if audit["split"]["sha256"]!=digest(split) or audit["mmad"]["sha256"]!=digest(qa):
        raise ValueError("Metadata changed during indexing")


if __name__=="__main__":
    from argparse import ArgumentParser
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.workspace.resolve() not in a.output.resolve().parents:
        raise ValueError("Use the assigned workspace")
    prepare_local(a.workspace.resolve(),a.output.resolve())
