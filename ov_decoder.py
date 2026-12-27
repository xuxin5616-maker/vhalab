"""Frozen Qwen2 half of a local LLaVA-OneVision checkpoint.

Single full-frame RGB tensor path (no AnyRes tiles). The visual tower and
projector are handled by frozen_towers, not by a downloaded modeling script.
The format follows the Qwen ChatML template with one newline between images.
"""
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from a_model_check import files
from build_visa import digest
from qwen_language import Qwen


PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def configuration(raw):
    """Use architecture values from the supplied model. No inferred RoPE scale."""
    from transformers import Qwen2Config
    if (raw["model_type"]!="llava_qwen" or raw.get("rope_scaling") or raw.get("use_sliding_window") or
            raw.get("tie_word_embeddings") or raw["hidden_act"]!="silu"):
        raise ValueError("Expected dense Qwen2 with full attention and an untied classifier")
    params = ("hidden_size","vocab_size","num_hidden_layers","num_attention_heads","num_key_value_heads",
              "intermediate_size","hidden_act","rms_norm_eps","max_position_embeddings")
    data = {k:raw[k] for k in params}
    if (raw["hidden_size"]%raw["num_attention_heads"] or
            raw["num_attention_heads"]%raw["num_key_value_heads"]):
        raise ValueError("Inconsistent grouped-query attention")
    theta = float(raw["rope_theta"])
    if not math.isfinite(theta) or theta<=0:
        raise ValueError("Invalid RoPE base")
    config = Qwen2Config(**data,rope_parameters={"rope_type":"default","rope_theta":theta},
                         use_cache=False,tie_word_embeddings=False,use_sliding_window=False)
    config._attn_implementation = "sdpa"
    return config


def initialize(raw,device,dtype):
    """Build directly in the requested device and dtype. All weights are replaced."""
    from transformers import Qwen2ForCausalLM
    cfg = configuration(raw)
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            model = Qwen2ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(original)
    model.requires_grad_(False).eval()
    dim = raw["hidden_size"]//raw["num_attention_heads"]
    expected = float(raw["rope_theta"])**(-torch.arange(0,dim,2,dtype=torch.float32)/dim)
    freq = model.model.rotary_emb.inv_freq.float().cpu()
    if not torch.allclose(freq,expected,rtol=1e-5,atol=1e-9):
        raise ValueError("Unexpected rotary frequency table")
    return model


@torch.no_grad()
def populate(model,shards):
    """Reject ambiguous, unrecognized or incomplete language parameter names."""
    params = dict(model.named_parameters())
    loaded = set()
    for path in shards:
        with safe_open(str(path),framework="pt",device="cpu") as source:
            for name in source.keys():
                if name.startswith(("model.vision_tower.","model.mm_projector.")) or name=="model.image_newline":
                    continue
                if name not in params or name in loaded:
                    raise ValueError("Unexpected or repeated language tensor "+name)
                value = source.get_tensor(name)
                if params[name].shape!=value.shape or not value.is_floating_point():
                    raise ValueError("Incompatible tensor "+name)
                params[name].copy_(value)
                loaded.add(name)
                del value
    missing = params.keys()-loaded
    if missing:
        raise ValueError("Missing parameters "+str(sorted(missing)[:4]))
    return dict(tensors=len(loaded),parameters=sum(p.numel() for p in params.values()))


def text_segments(question,shots):
    if not question.strip() or shots not in (0,1) or any(v in question for v in ("<image>","<|im_start|>","<|im_end|>")):
        raise ValueError("Expected an ordinary text question")
    return [PREFIX]+["\n"]*shots+["\n"+question+SUFFIX]


def assemble(segments,images):
    if len(segments)!=len(images)+1 or len(images) not in (1,2):
        raise ValueError("Expected one optional support")
    parts = []
    for text,view in zip(segments,images):
        if (text.ndim!=2 or view.ndim!=2 or view.shape!=images[0].shape or
                view.shape[1]!=text.shape[1] or not len(text) or not len(view)):
            raise ValueError("Invalid embeddings")
        parts.extend((text,view.to(text)))
    parts.append(segments[-1])
    return torch.cat(parts)[None]


class Decoder:
    """Use an explicit splice and score the very next language token."""
    score = Qwen.score

    def __init__(self,model,tokenizer):
        self.model,self.tokenizer = model,tokenizer
        self.embed = model.get_input_embeddings()
        self.device = self.embed.weight.device
        self.letters = {}
        specials = []
        for key in ("<|im_start|>","<|im_end|>","A","B","C","D","E","F"):
            ids = self.ids(key)
            if len(ids)!=1 or not 0<=ids[0]<model.config.vocab_size:
                raise ValueError("Expected a single in-vocabulary token for "+key)
            if len(key)==1:
                self.letters[key] = ids[0]
            else:
                specials.append(ids[0])
        if len(set(specials+list(self.letters.values())))!=8:
            raise ValueError("Aliased control or answer token")

    def ids(self,text):
        return self.tokenizer.encode(text,add_special_tokens=False).ids

    def text(self,question,shots):
        pieces = [self.ids(v) for v in text_segments(question,shots)]
        if any(not piece for piece in pieces):
            raise ValueError("Missing text separator")
        return [self.embed(torch.tensor(v,device=self.device,dtype=torch.long)) for v in pieces]

    def forward(self,x):
        if x.ndim!=3 or x.shape[1]>self.model.config.max_position_embeddings:
            raise ValueError("Context outside decoder limit")
        return self.model(inputs_embeds=x,use_cache=False,logits_to_keep=1,return_dict=True).logits[:,-1].float()

    def verify(self,question,images):
        """Cross-check inline embedding assembly against scatter and the explicit LM head.

        This verifies the implemented single-view path, not equivalence to AnyRes.
        """
        seq = self.text(question,len(images)-1)
        whole = assemble(seq,images)
        ids = []
        index = []
        for v in text_segments(question,len(images)-1)[:-1]:
            ids.extend(self.ids(v))
            index.extend(range(len(ids),len(ids)+len(images[0])))
            ids.extend([0]*len(images[0]))
        ids.extend(self.ids(text_segments(question,len(images)-1)[-1]))
        replay = self.embed(torch.tensor(ids,device=self.device))[None]
        replay[0,index] = torch.cat(images).to(replay)
        if not torch.equal(replay,whole):
            raise ValueError("Prompt/image indexing failed")
        direct = self.forward(whole)[0]
        hidden = self.model.model(inputs_embeds=replay,use_cache=False,return_dict=True).last_hidden_state
        second = self.model.lm_head(hidden[:,-1:])[0,0].float()
        error = torch.linalg.vector_norm(direct-second)/direct.norm().clamp_min(1e-7)
        if not torch.isfinite(error) or error>1e-5 or direct.argmax()!=second.argmax():
            raise ValueError("Decoder replay drift")
        return dict(relative_error=float(error),max_error=float((direct-second).abs().max()),
                    length=len(ids),visual_tokens=len(index),same_embedding=True,same_top1=True)


def load_decoder(folder,device):
    from tokenizers import Tokenizer
    import transformers
    folder = Path(folder).resolve()
    cfg,tok = folder/"config.json",folder/"tokenizer.json"
    if any(not v.is_file() or v.is_symlink() for v in (cfg,tok)):
        raise FileNotFoundError("Local model configuration and tokenizer required")
    raw = json.loads(cfg.read_text(encoding="utf8"))
    if ((raw["hidden_size"],raw["vocab_size"],raw["num_hidden_layers"],raw["num_attention_heads"])
            !=(3584,152064,28,28) or raw.get("mm_projector_type")!="mlp2x_gelu"):
        raise ValueError("Expected the inspected OneVision 7B checkpoint")
    shards = files(folder)
    if not shards or set(folder.glob("model*.safetensors"))!=set(shards):
        raise ValueError("Use local safetensors files without links")
    if device=="cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support required")
    net = initialize(raw,device,torch.bfloat16 if device=="cuda" else torch.float32)
    info = populate(net,shards)
    decoder = Decoder(net,Tokenizer.from_file(str(tok)))
    info.update(configuration=digest(cfg),tokenizer=digest(tok),transformers=transformers.__version__,
                checkpoint=folder.name,shards={p.name:p.stat().st_size for p in shards},
                width=raw["hidden_size"],kv_heads=raw["num_key_value_heads"],theta=raw["rope_theta"],
                dtype=str(decoder.embed.weight.dtype),letters=decoder.letters)
    return decoder,info
