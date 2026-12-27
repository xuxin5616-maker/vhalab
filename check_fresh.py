"""Check shot independence, registration, file integrity and retrieval semantics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from build_visa import digest
from fresh_index import load_index, write_json
from fresh_scores import exclusion, neighbors, write_map
from fresh_audit import check_map, model_view
from package_pilot import write
from visa_experts import maps
from local_annotations import annotations, table, pick


def bad(f):
    try:
        f()
    except (ValueError,FileExistsError):
        return
    raise AssertionError("Expected invalid input to be refused")


def test():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    side = 9
    feat = F.normalize(torch.randn(3,side**2,14),dim=-1)
    x,ref,other = feat
    ignored = exclusion(side,"cpu")
    both = maps(x[None],ref,side,include_group=False)
    zero,zi = neighbors(x,None,side,ignored)
    one,oi = neighbors(x,ref,side,ignored)
    torch.testing.assert_close(both["zero"][0],zero)
    torch.testing.assert_close(both["one"][0],one)
    assert not torch.allclose(one,neighbors(x,other,side,ignored)[0])
    for bank,idx,field in ((x,zi,zero),(ref,oi,one)):
        restored = 1-(x.reshape(side,side,1,-1)*bank[idx.long()]).sum(-1).mean(-1)
        torch.testing.assert_close(restored,field)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root/"split.csv"
        content = "object,split,label,image,mask\nb,test,normal,b.jpg,\na,test,anomaly,a.jpg,a.png\n"
        csv_path.write_bytes(content.encode("utf8"))
        original = table(csv_path)
        csv_path.write_bytes(content.replace("\n","\r\n").encode("utf-8-sig"))
        assert table(csv_path)==original
        bad(lambda:pick("1cls.csv",[csv_path],False))
        meta_file = root/"test.json"
        questions = {"VisA/x":{"conversation":[{"Answer":"A","Options":{"A":"yes","B":"no"}}]}}
        meta_file.write_bytes(json.dumps(questions).encode("utf8"))
        refqa = annotations(meta_file)
        questions["other"] = {}
        meta_file.write_bytes(json.dumps(questions,sort_keys=True,indent=2).encode("utf-8-sig"))
        assert annotations(meta_file)==refqa
        questions["VisA/x"]["conversation"][0]["Answer"] = "B"
        meta_file.write_bytes(json.dumps(questions).encode("utf8"))
        assert annotations(meta_file)!=refqa
        bad(lambda:pick("mmad.json",[meta_file],False))
        meta_file.write_bytes(b'{"VisA/x":{},"VisA/x":{}}')
        bad(lambda:annotations(meta_file))
        levels = [.2,.7]
        for shot,values,idx in [("zero",zero,zi),("one",one,oi)]:
            dest = root/(shot+".npz")
            h = write_map(dest,values,idx,levels)
            assert digest(dest)==h
            check_map(dest,side,shot,levels)
            bad(lambda:write_map(dest,values,idx,levels))
            bad(lambda:check_map(dest,side,shot,[.3,.9]))
            assert digest(dest)==h
        zi[1,1,0] = side+1
        write_map(root/"bad.npz",zero,zi,levels)
        bad(lambda:check_map(root/"bad.npz",side,"zero",levels))
        row = dict(id="q_a",product="product",image="rgb/q_a.jpg",reference="rgb/r_b.jpg",size_wh=[640,512])
        rows = [row]
        write(root/"photos.jsonl",rows)
        meta = dict(rgb_order_sha256=digest(root/"photos.jsonl"),queries=1,references=1)
        write_json(root/"index_complete.json",meta)
        assert load_index(root)[0]==rows
        z = list(model_view(rows,["dino"],"zero"))[0]
        o = list(model_view(rows,["dino"],"one"))[0]
        assert "reference" not in z and o["reference"]==row["reference"]
        assert z["maps"]=={"dino":"heatmaps/dino/zero/q_a.npz"}
        assert o["maps"]=={"dino":"heatmaps/dino/one/q_a.npz"}
        (root/"photos.jsonl").write_text(json.dumps(dict(row,gt=1))+"\n",encoding="utf8")
        bad(lambda:load_index(root))
        meta["rgb_order_sha256"] = digest(root/"photos.jsonl")
        (root/"index_complete.json").write_text(json.dumps(meta),encoding="utf8")
        bad(lambda:load_index(root))
    print("Fresh 0/1-shot correspondence and immutable outputs passed")


if __name__=="__main__":
    test()
