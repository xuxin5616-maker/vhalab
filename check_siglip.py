"""Test the expert's field of view without installing or loading any weights."""
from pathlib import Path
from types import SimpleNamespace

import torch

from frozen_towers import Tower
from multi_run import plan
from server_run import ROOT
from siglip_expert import SiglipExpert


def test():
    torch.manual_seed(55)
    torch.set_num_threads(1)
    net = SiglipExpert.__new__(SiglipExpert)
    net.w = {"embeddings.patch_embedding.weight":torch.randn(8,3,14,14),
             "embeddings.patch_embedding.bias":torch.randn(8)}
    net.pos = torch.randn(1,729,8)
    im = torch.randn(3,384,384)
    # Identical convolution and positions for the same visible pixels.
    x = net.embed(im[:,:378,:378])
    torch.testing.assert_close(x,Tower.embed(net,im))
    assert x.shape==(1,729,8)
    im[:,-1,-1] += 50.
    torch.testing.assert_close(x,Tower.embed(net,im))
    im[:,377,377] += 50.
    z = net.embed(im[:,:378,:378])
    assert not torch.equal(z,x) and torch.equal(z[:,:-1],x[:,:-1])
    root = Path("test")
    a = SimpleNamespace(workspace=root,output=root/"data"/"new",device="cuda",model=root/"model",threads=3)
    jobs = list(plan(a,root/"expert"))
    assert len(jobs)==11 and all((ROOT/(j[0]+".py")).is_file() and "--download" not in j for j in jobs)
    assert [q[q.index("--encoder")+1] for q in jobs if q[0]=="fresh_scores"]==["siglip","texture","qwen35"]
    assert jobs[6][0]==jobs[-1][0]=="fresh_audit" and "--check-only" in jobs[-1]
    from independent_run import plan as independent
    a.batch_edits,a.pixels = 1,384**2
    cross = list(independent(a,root/"generated",root/"transfer",root/"images",root/"qa.json"))
    assert len(cross)==21 and all((ROOT/(j[0]+".py")).is_file() and "--download" not in j for j in cross)
    assert [j[0] for j in cross[2:4]]==["fresh_export","fresh_export"]
    assert [j[0] for j in cross[4:8]]==["matched_qa","paired_answers","matched_qa","option_control"]
    assert cross[12][0]=="train_writers" and "--mmad" not in cross[12] and "--index" not in cross[12]
    assert cross[12][cross[12].index("--maps")+1]==root/"generated"/"source_siglip"
    assert all(j[j.index("--maps")+1].name=="siglip" for j in cross if j[0] in ("writer_eval","matched_qa"))
    assert len({j[j.index("--output")+1] for j in cross if "--output" in j})==20
    print("OK: detector embedding field, terminal pixel, verified three-expert offline and cross-model plans")


if __name__=="__main__":
    test()
