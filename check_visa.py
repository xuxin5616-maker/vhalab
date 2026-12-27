"""Run with python check_visa.py. No real data, network or weights are used."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import normalize

from build_visa import collect
from visa_experts import maps


def test_split():
    with TemporaryDirectory() as root:
        csv = Path(root)/"split.csv"
        file = Path(root)/"qa.json"
        csv.write_text("object,split,label,image,mask\n"
                       "a,train,normal,a/train/1.JPG,\n"
                       "a,test,normal,a/normal/2.JPG,\n"
                       "a,test,anomaly,a/bad/2.JPG,a/bad/2.png\n"
                       "a,test,anomaly,a/bad/3.JPG,a/bad/3.png\n", encoding="utf-8")
        def question(letter):
            return {"similar_templates": ["VisA/a/train/good/1.JPG"],
                    "conversation": [{"type":"Anomaly Detection", "Answer":letter,
                                      "Options":{"A":"No.", "B":"Yes."}}]}
        qa = {"VisA/a/test/good/2.JPG": question("A"),
              "VisA/a/test/bad/2.JPG": question("B"),
              "VisA/a/test/bad/3.JPG": question("A")}
        file.write_text(json.dumps(qa), encoding="utf-8")
        rows, audit = collect(csv, file, 91, 1)
        assert audit["blocked"] == [{"id":"VisA/a/test/bad/3.JPG", "flags":["detection_conflict"]}]
        assert len(rows["queries"]) == 3 and len(rows["pilot"]) == 2
        assert {r["gt"] for r in rows["pilot"]} == {0, 1}
        assert {r["reference"] for r in rows["pilot"]} == {"a/train/1.JPG"}
        try:
            collect(csv,file,91,1,offset=1)
        except ValueError as exc:
            assert "Insufficient" in str(exc)
        else:
            raise AssertionError("A new cohort reused occupied rows")
        qa["VisA/a/test/good/2.JPG"]["similar_templates"] = ["VisA/a/test/good/2.JPG"]
        file.write_text(json.dumps(qa), encoding="utf-8")
        try:
            collect(csv, file, 91, 1)
        except ValueError as exc:
            assert "template" in str(exc)
        else:
            raise AssertionError("An invalid reference was accepted")


def test_independence():
    torch.manual_seed(91)
    torch.set_num_threads(1)
    x = normalize(torch.randn(5, 36, 9), dim=-1)
    ref = normalize(torch.randn(36, 9), dim=-1)
    orig = maps(x, ref, 6)
    independent = maps(x[:1],ref,6,include_group=False)
    assert set(independent)=={"one","zero"}
    for k in independent:
        torch.testing.assert_close(independent[k],orig[k][:1])
    other = maps(x, -ref, 6)
    for k in ("zero", "group"):
        torch.testing.assert_close(orig[k], other[k])
    assert not torch.allclose(orig["one"], other["one"])
    y = x.clone()
    y[1:] = torch.roll(y, 1, dims=-1)[1:]
    new = maps(y, ref, 6)
    for k in ("zero", "one"):
        torch.testing.assert_close(orig[k][0], new[k][0])
    assert not torch.allclose(orig["group"][0], new["group"][0])
    # Count each other image only once. No search in the query's own tokens.
    brute = torch.stack([1-(x[0] @ peer.T).max(1).values for peer in x[1:]])
    torch.testing.assert_close(orig["group"][0].flatten(), brute.sort(0).values[:3].mean(0))


if __name__ == "__main__":
    test_split()
    test_independence()
    print("OK: join, conflicts, split isolation, reference and peer independence")
