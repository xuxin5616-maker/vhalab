"""Check this process' model runtime and chosen CUDA device before any downloads."""
import argparse
import json
import os
from pathlib import Path
import sys


def inspect(device,model):
    import torch
    print("PyTorch",torch.__version__,"CUDA runtime",torch.version.cuda,flush=True)
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this environment")
        x = torch.ones((32,32),device="cuda",dtype=torch.float32)
        if (x@x).mean().item()!=32.:
            raise RuntimeError("CUDA computation failed")
        print("FP32 matmul passed",torch.cuda.get_device_name(0),flush=True)
    import torchvision
    import transformers
    from transformers import Dinov2Model
    info = dict(python=sys.version.split()[0],torch=torch.__version__,torchvision=torchvision.__version__,
                transformers=transformers.__version__,device=device,
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES","inherited"),
                dinov2=Dinov2Model.__name__)
    if model:
        from transformers import Qwen3_5ForConditionalGeneration
        cfg = json.loads((model/"config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type")!="qwen3_5" or not any(model.glob("model*.safetensors")):
            raise ValueError("Expected an unpacked Qwen3.5 dense multimodal safetensors checkpoint")
        vision = cfg["vision_config"]
        if (vision["patch_size"],vision["spatial_merge_size"],vision["temporal_patch_size"])!=(16,2,2):
            raise ValueError("Check the processor and merger convention")
        for file in model.glob("model*.safetensors.index.json"):
            shard_names = set(json.loads(file.read_text(encoding="utf-8"))["weight_map"].values())
            if any(Path(name).name!=name or not (model/name).is_file() for name in shard_names):
                raise ValueError("A local model shard is missing")
        info.update(model_class=Qwen3_5ForConditionalGeneration.__name__,vision_width=vision["hidden_size"],
                    language_width=vision["out_hidden_size"])
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to this Python process")
        if model and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The chosen CUDA device must support BF16 for this Qwen experiment")
        free,total = torch.cuda.mem_get_info(0)
        info.update(cuda=torch.version.cuda,name=torch.cuda.get_device_name(0),logical_device=0,fp32_matmul=True,
                    free_mib=free//(1024**2),total_mib=total//(1024**2))
    return info


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cuda","cpu"),required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a = parser.parse_args()
    result = inspect(a.device,a.model)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2)
    print(result,flush=True)
