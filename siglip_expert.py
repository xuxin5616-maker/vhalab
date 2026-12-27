"""A separate frozen SigLIP expert with full detector coverage.

Scale the whole photo to exactly 27*14 pixels. At the original processor's
384 the terminal six pixels are not embedded. Using 378 instead keeps the
learned 27-by-27 positions and assigns every raw image coordinate to a cell.
This is a detector variant, not a change to either language model's input.
"""
import json

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from frozen_towers import Tower,read_vision
from fresh_index import local_path


class SiglipExpert(Tower):
    encoder = "siglip"
    grid = 27
    kind = "onevision"
    depth = 26
    patch = 14

    def __init__(self,weights,device):
        config = json.loads(local_path(weights,"config.json").read_text(encoding="utf-8"))
        cfg = config.get("vision_config",config)
        if (cfg.get("hidden_size"),cfg.get("num_attention_heads"),cfg.get("num_hidden_layers"),
                cfg.get("patch_size",14),cfg.get("image_size",384))!=(1152,16,27,14,384):
            raise ValueError("Use a frozen SigLIP SO400M patch14-384 checkpoint")
        if cfg.get("hidden_act","gelu_pytorch_tanh") not in ("gelu_pytorch_tanh","gelu_new"):
            raise ValueError("Nonstandard activation")
        if cfg.get("layer_norm_eps",1e-6)!=1e-6:
            raise ValueError("Nonstandard norm")
        self.device = device
        self.w = {k:x.to(device) for k,x in read_vision(weights,{"vision_model.":""}).items()
                  if k.startswith(("embeddings.","encoder.")) and not k.startswith("encoder.layers.26.")}
        self.pos = self.w["embeddings.position_embedding.weight"].unsqueeze(0)
        if self.pos.shape!=(1,729,1152) or self.w["embeddings.patch_embedding.weight"].shape!=(1152,3,14,14):
            raise ValueError("Incorrect SigLIP weights")

    def embed(self,image):
        if image.shape!=(3,378,378):
            raise ValueError("Detector input should cover precisely the embedded field")
        x = F.conv2d(image[None],self.w["embeddings.patch_embedding.weight"],
                     self.w["embeddings.patch_embedding.bias"],stride=14)
        return x.flatten(2).transpose(1,2)+self.pos

    @torch.no_grad()
    def __call__(self,path):
        with Image.open(path) as im:
            if im.getexif().get(274,1)!=1:
                raise ValueError("Use an unrotated detector frame")
            data = np.array(im.convert("RGB").resize((378,378),Image.Resampling.BICUBIC))
        view = torch.from_numpy(data).permute(2,0,1).to(self.device).float().div(127.5).sub(1.)
        blocks = [self.depth-k for k in (9,18,26)]
        states = self.prefix(view,blocks)
        values = [F.normalize(states[t][0],dim=-1) for t in blocks]
        return F.normalize(torch.cat(values,dim=-1),dim=-1)
