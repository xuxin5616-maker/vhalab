"""Single-view diagnostic paths, not replacements for the models' image processors.

PyTorch FP32, one square RGB view at 384. No language weights, remote code, or hub
access. Splitting the forward lets several perturbations share the frozen prefix.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import torch.nn.functional as F


def rgb(path):
    with Image.open(path) as image:
        data = np.array(image.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC))
    return torch.from_numpy(data).permute(2, 0, 1).float().div(127.5).sub(1)


def read_vision(model, prefixes):
    """Read only matching tensors from native safetensors shards, all on CPU."""
    model = Path(model)
    files = [model] if model.is_file() else sorted(model.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError("Expected a native checkpoint directory or a vision subset")
    tensors = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                for prefix, replacement in prefixes.items():
                    if key.startswith(prefix):
                        short = replacement + key[len(prefix):]
                        if short in tensors:
                            raise ValueError("Multiple checkpoints in this directory: " + short)
                        tensors[short] = f.get_tensor(key).float()
    if not tensors:
        raise ValueError("No matching visual weights. Check model name and checkpoint format")
    return tensors


class Tower:
    """x has shape [batch, patches, 1152]. Weights stay frozen, x can carry gradients."""
    def __init__(self, kind, model, connector_only=False):
        if kind == "onevision":
            self.patch, self.group, self.depth, self.out = 14, 1, 26, 3584
            prefixes = {"model.vision_tower.vision_tower.vision_model.": "",
                        "model.mm_projector.": "projector."}
        elif kind == "qwen35":
            self.patch, self.group, self.depth, self.out = 16, 2, 27, 4096
            prefixes = {"model.visual.": ""}
        else:
            raise ValueError("Expected onevision or qwen35")
        self.kind = kind
        if connector_only:
            prefixes = ({"model.mm_projector.": "projector."} if kind == "onevision" else
                        {"model.visual.merger.": "merger."})
        self.w = read_vision(model, prefixes)
        self.side = 384 // self.patch
        self.count = self.side ** 2
        self.pack = self.group ** 2
        n, g = self.side, self.group
        self.order = torch.arange(n*n).reshape(n//g, g, n//g, g).permute(0, 2, 1, 3).flatten()
        if connector_only:
            return
        if kind == "qwen35":
            # Absolute 2-D interpolation uses both endpoints. RoPE uses original
            # patch coordinates in the same 2x2-group-major order as the processor.
            p = self.w["pos_embed.weight"].view(48, 48, 1152).permute(2, 0, 1)
            p = F.interpolate(p[None], size=(n, n), mode="bilinear", align_corners=True)
            self.pos = p.flatten(2).transpose(1, 2)[:, self.order]
            inv = 1 / (10000 ** (torch.arange(0, 36, 2).float()/36))
            coords = torch.stack((self.order//n, self.order % n), -1)
            freq = (coords[..., None]*inv).flatten(1).repeat(1, 2)
            self.cos, self.sin = freq.cos(), freq.sin()
        else:
            self.pos = self.w["embeddings.position_embedding.weight"].unsqueeze(0)
        if self.pos.shape != (1, self.count, 1152):
            raise ValueError("Unexpected positional table")

    def to(self, device):
        self.w = {k: v.to(device) for k, v in self.w.items()}
        for key in ("pos", "cos", "sin", "order"):
            if hasattr(self, key):
                setattr(self, key, getattr(self, key).to(device))
        return self

    def linear(self, x, name):
        return F.linear(x, self.w[name+".weight"], self.w[name+".bias"])

    def norm(self, x, name):
        return F.layer_norm(x, (1152,), self.w[name+".weight"], self.w[name+".bias"], eps=1e-6)

    def embed(self, image):
        if not hasattr(self, "pos"):
            raise RuntimeError("Cannot compute the visual prefix with only connector weights")
        image = image.to(self.pos.device)
        if tuple(image.shape) != (3, 384, 384):
            raise ValueError("Pass one normalized 384x384 view")
        if self.kind == "onevision":
            key = "embeddings.patch_embedding"
            x = F.conv2d(image[None], self.w[key+".weight"], self.w[key+".bias"], stride=14)
            return x.flatten(2).transpose(1, 2) + self.pos
        # A still frame occupies both temporal slots of the Conv3d.
        t = image[None, :, None].expand(-1, -1, 2, -1, -1)
        x = F.conv3d(t, self.w["patch_embed.proj.weight"], self.w["patch_embed.proj.bias"],
                     stride=(2, 16, 16))
        return x.flatten(2).transpose(1, 2)[:, self.order] + self.pos

    def rotary(self, x):
        first, second = x.chunk(2, dim=-1)
        return x*self.cos + torch.cat((-second, first), dim=-1)*self.sin

    def block(self, x, i):
        batch, n, d = x.shape

        def split(t):
            return t.reshape(batch, n, 16, 72).transpose(1, 2)

        if self.kind == "onevision":
            base = f"encoder.layers.{i}."
            y = self.norm(x, base+"layer_norm1")
            q, k, v = [split(self.linear(y, base+"self_attn."+t+"_proj")) for t in "qkv"]
            out, norm, fc1, fc2 = "self_attn.out_proj", "layer_norm2", "mlp.fc1", "mlp.fc2"
        else:
            base = f"blocks.{i}."
            y = self.norm(x, base+"norm1")
            q, k, v = [split(t) for t in self.linear(y, base+"attn.qkv").chunk(3, dim=-1)]
            q, k = self.rotary(q), self.rotary(k)
            out, norm, fc1, fc2 = "attn.proj", "norm2", "mlp.linear_fc1", "mlp.linear_fc2"
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, n, d)
        x = x + self.linear(y, base+out)
        y = self.linear(self.norm(x, base+norm), base+fc1)
        return x + self.linear(F.gelu(y, approximate="tanh"), base+fc2)

    def project_groups(self, x):
        """Only for the two local, non-attentive connectors. No views are mixed."""
        if x.ndim != 3 or x.shape[-1] != 1152 or x.shape[1] % self.pack:
            raise ValueError("Expected [batch, complete consecutive patches, 1152]")
        size = x.shape[1]//self.pack
        if self.kind == "onevision":
            # Native LLaVA takes hidden_states[-1] before post_layernorm.
            z = self.linear(F.gelu(self.linear(x, "projector.0")), "projector.2")
        else:
            x = self.norm(x, "merger.norm").reshape(x.shape[0], -1, 4608)
            z = self.linear(F.gelu(self.linear(x, "merger.linear_fc1")), "merger.linear_fc2")
        if z.shape[1:] != (size, self.out):
            raise ValueError("Wrong connector or checkpoint width")
        return z

    def project(self, x):
        if x.shape[1] != self.count:
            raise ValueError("Expected the full grid of one view per batch entry")
        return self.project_groups(x)

    def prefix(self, image, remaining):
        remaining = set(remaining)
        if not remaining or min(remaining) < 0 or max(remaining) > self.depth:
            raise ValueError("Invalid number of remaining transformer blocks")
        x = self.embed(image)
        states = {}
        for i in range(self.depth+1):
            if self.depth-i in remaining:
                states[self.depth-i] = x
            if self.depth-i == min(remaining):
                break
            x = self.block(x, i)
        return states

    def tail(self, x, remaining):
        if not 0 <= remaining <= self.depth:
            raise ValueError("Invalid remaining depth")
        for i in range(self.depth-remaining, self.depth):
            x = self.block(x, i)
        return self.project(x)
