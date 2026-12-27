"""Read architecture metadata for the owner's existing LLaVA / SigLIP weights.

Only known model directories are consulted. No model code, weights, remote
resources or arbitrary deserialization. Tensor names and shapes come from the
local safetensors index. This report prints no images or individual predictions.
"""
from collections import Counter
import json
from pathlib import Path
import sys

CANDIDATES = ("siglip-so400m-patch14-384","llava-onevision-qwen2-7b-ov","llava-next-interleave-qwen-7b")


def files(folder):
    return sorted(f for f in folder.glob("model*.safetensors")
                  if f.is_file() and not f.is_symlink() and f.resolve().parent==folder)


def describe(owner):
    from safetensors import safe_open
    base = owner/"data"/"checkpoints"
    if owner not in base.resolve().parents:
        raise ValueError("Unexpected weight root")
    for name in CANDIDATES:
        folder = base/name
        if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent!=base:
            print(name,"not present")
            continue
        config = folder/"config.json"
        if not config.is_file() or config.is_symlink():
            print(name,"no configuration")
            continue
        data = json.loads(config.read_text(encoding="utf8"))
        shards = files(folder)
        print(name,len(shards),"local tensor shards","tokenizer",(folder/"tokenizer.json").is_file())
        for cfg in (data,data.get("vision_config",{}),data.get("text_config",{})):
            if cfg:
                print(*(str(cfg.get(k,"-"))[:28] for k in ("model_type","hidden_size","intermediate_size",
                      "num_attention_heads","num_hidden_layers","vocab_size","image_size","patch_size","hidden_act")))
        print("Projector",data.get("mm_projector_type"),"vision layer",data.get("mm_vision_select_layer"),
              "patch merge",data.get("mm_patch_merge_type"),"context",data.get("max_position_embeddings"))
        seen = Counter()
        names = ("embeddings.patch_embedding.weight","mm_projector.0.weight","mm_projector.2.weight",
                 "embed_tokens.weight","lm_head.weight","image_newline","embeddings.position_embedding.weight")
        for path in shards:
            with safe_open(str(path),framework="pt",device="cpu") as src:
                for key in src.keys():
                    if key.endswith(names) and "text_model" not in key:
                        print(key,src.get_slice(key).get_shape())
                    if key.endswith("layer_norm1.weight") and "vision" in key:
                        seen["vision_layers"]+=1
                    if key.endswith("input_layernorm.weight"):
                        seen["text_layers"]+=1
        print(dict(seen))


if __name__=="__main__":
    sys.dont_write_bytecode = True
    from a_overview import owner_path
    describe(owner_path())
