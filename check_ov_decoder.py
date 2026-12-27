"""Optional Transformers smoke test on a tiny random decoder and toy tokenizer."""
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save_file
import torch

from ov_decoder import Decoder,assemble,initialize,populate,text_segments
from qwen_language import triad


class Toy:
    def encode(self,t,add_special_tokens=False):
        from types import SimpleNamespace
        special = {"<|im_start|>":3,"<|im_end|>":4}
        ids = [special[t]] if t in special else [5+ord(x)%91 for x in t]
        return SimpleNamespace(ids=ids)


def smoke():
    torch.manual_seed(811)
    torch.set_num_threads(1)
    raw = dict(hidden_size=32,vocab_size=103,num_hidden_layers=2,num_attention_heads=4,
               num_key_value_heads=2,hidden_act="silu",max_position_embeddings=1024,
               model_type="llava_qwen",intermediate_size=64,rms_norm_eps=1e-6,rope_theta=1e6)
    for dtype in (torch.float32,torch.bfloat16):
        net = initialize(raw,"cpu",dtype)
        original = {k:t.clone() for k,t in net.named_parameters()}
        with TemporaryDirectory() as temp:
            p = Path(temp)/"model.safetensors"
            save_file(dict(original,**{"model.image_newline":torch.randn(32)}),str(p))
            other = initialize(raw,"cpu",dtype)
            assert populate(other,[p])["tensors"]==len(original)
            for k,t in other.named_parameters():
                assert torch.equal(original[k],t)
            try:
                populate(other,[p,p])
            except ValueError:
                pass
            else:
                raise AssertionError("Duplicate shard accepted")
        dec = Decoder(other,Toy())
        for shots in (0,1):
            q = triad("pcb2",shots)
            imgs = [torch.randn(13,32) for _ in range(shots+1)]
            result = dec.verify(q,imgs)
            assert result["visual_tokens"]==13*len(imgs)
            prefix = dec.text(q,shots)
            a = assemble(prefix,imgs)
            scores = dec.forward(a)[0]
            choice = dec.score(scores)
            assert choice["choice"] in "AB"
            b = assemble(prefix,[imgs[0]+.1*torch.randn_like(imgs[0]),*imgs[1:]])
            changed = (a!=b).any(-1)[0].nonzero().flatten()
            assert int(changed.min())>=len(prefix[0]) and int(changed.max())<len(prefix[0])+13
            assert not torch.equal(scores,dec.forward(b)[0])
            assert len(text_segments(q,shots))==2+shots
            print(dtype,shots,result,flush=True)


if __name__=="__main__":
    smoke()
