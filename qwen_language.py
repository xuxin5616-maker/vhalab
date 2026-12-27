"""Frozen Qwen3.5, first-token multiple choice margins with native image positions.

One-image and two-image inputs use separate prompts. Only the first image is
ever updated. The full processor and decoder forward is the reference path.
No GUI, network, remote code, model updates or generation caches.
"""
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch


NAMES = {
    "candle": "candles", "capsules": "capsules", "cashew": "cashew",
    "chewinggum": "chewing gum", "fryum": "fryum", "pipe_fryum": "pipe-shaped fryum",
    "macaroni1": "macaroni", "macaroni2": "macaroni",
    **{f"pcb{i}": "printed circuit board" for i in range(1, 5)},
    "bottle": "glass bottle", "hazelnut": "hazelnut", "carpet": "carpet", "tile": "marble tile",
    "cable": "cable", "capsule": "capsule", "grid": "grid", "leather": "leather",
    "metal_nut": "metal nut", "pill": "pill", "screw": "screw", "toothbrush": "toothbrush",
    "transistor": "transistor", "wood": "wood", "zipper": "zipper",
}


def triad(product, shots, reversed_options=False):
    """VisA product names adapted to the Triad MVTec v0 and v0 1-shot format."""
    name = NAMES[product]
    if shots == 0:
        prompt = f"Are there any defects on the {name} in this image?"
    elif shots == 1:
        obj = ("acceptable "+name if name in ("candles", "capsules", "macaroni", "chewing gum")
               else "an acceptable "+name)
        prompt = (f"The second image shows {obj}. Compare with the acceptable {name}, "
                  f"find out whether there are defects on the {name} in the first image.")
    else:
        raise ValueError("Use zero or one normal reference")
    options = "A. No\nB. Yes" if reversed_options else "A. Yes\nB. No"
    return f"{prompt}\n{options}\nAnswer with the option's letter from the given choices directly."


def read_rgb(path):
    with Image.open(path) as im:
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Resolve rotations in both detector and RGB source before scoring")
        return im.convert("RGB")


@dataclass
class View:
    before: torch.Tensor             # [patches, vision width], before the merger
    after: torch.Tensor              # [groups, LM width], after the merger
    grid: tuple                      # (1, grid height, grid width)


@dataclass
class Context:
    embeddings: torch.Tensor
    positions: torch.Tensor
    attention: torch.Tensor
    indexes: torch.Tensor            # query only, supports are kept intact


class Qwen:
    def __init__(self, path, device="cpu", pixels=384*384, dtype=None):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        if not Path(path).is_dir() or pixels < 65536:
            raise ValueError("Need local checkpoint and maximum area >= 65536 pixels")
        self.device = torch.device(device)
        dt = dtype or (torch.float32 if self.device.type == "cpu" else torch.bfloat16)
        self.pair_native = dt != torch.float32
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.proc.image_processor.size = {"shortest_edge":65536, "longest_edge":pixels}
        # A single visible device needs no model dispatch or Accelerate.
        # Load with the final dtype before transferring to avoid an FP32 copy.
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=dt, attn_implementation="sdpa").to(self.device)
        self.model.eval().requires_grad_(False)
        c = self.model.config.vision_config
        if (c.patch_size, c.spatial_merge_size, c.temporal_patch_size) != (16, 2, 2):
            raise ValueError("Unsupported sequence convention")
        self.merger = self.model.model.visual.merger
        self.image_id = self.model.config.image_token_id
        self.width = c.hidden_size
        self.out = c.out_hidden_size
        self.max_pixels = pixels
        self.letters = {}
        for key in "ABCDEF":
            ids = self.proc.tokenizer.encode(key, add_special_tokens=False)
            if len(ids) != 1 or self.proc.tokenizer.decode(ids) != key:
                raise ValueError("This implementation expects one token per option letter")
            self.letters[key] = ids[0]

    def prompt(self, question, count):
        if not 1 <= count <= 2:
            raise ValueError("Expected one query and at most one support")
        content = [{"type":"image"} for _ in range(count)] + [{"type":"text", "text":question}]
        return self.proc.apply_chat_template([{"role":"user", "content":content}],
                                             add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)

    def inputs(self, images, question):
        text = self.prompt(question, len(images))
        batch = self.proc(images=images, text=[text], return_tensors="pt")
        if "mm_token_type_ids" not in batch:
            raise ValueError("A Qwen3.5 processor with mm_token_type_ids is required")
        if batch.image_grid_thw.size(0) != len(images):
            raise ValueError("Missing query or support")
        return batch.to(self.device)

    @torch.no_grad()
    def encode(self, image):
        # The official processor is also used in the direct forward check.
        batch = self.proc.image_processor(images=[image], return_tensors="pt").to(self.device)
        return self.encode_values(batch.pixel_values, batch.image_grid_thw)

    @torch.no_grad()
    def encode_values(self, values, thw):
        if tuple(thw.shape) != (1, 3):
            raise ValueError("Encode one still image at a time")
        return self.encode_group(values,thw)[0]

    @torch.no_grad()
    def encode_group(self,values,thw):
        """Use the processor's true packed shape, including the support in BF16."""
        if tuple(thw.shape) not in ((1,3),(2,3)):
            raise ValueError("Expected one or two image grids")
        grids = [tuple(v) for v in thw.tolist()]
        counts = []
        for t,h,w in grids:
            if t!=1 or h%2 or w%2 or min(h,w)<2 or h*w*256>self.max_pixels:
                raise ValueError(f"Invalid still-image grid {t,h,w}")
            counts.append(h*w)
        if values.size(0)!=sum(counts):
            raise ValueError("Processor patch count mismatch")
        out = self.model.model.get_image_features(pixel_values=values,image_grid_thw=thw,return_dict=True)
        chunks = out.last_hidden_state.split(counts,dim=0)
        if len(out.pooler_output)!=len(counts):
            raise ValueError("Unexpected number of merged images")
        views = []
        for grid,n,x,z in zip(grids,counts,chunks,out.pooler_output):
            if x.shape!=(n,self.width) or z.shape!=(n//4,self.out):
                raise ValueError("Token counts or channel dimensions disagree")
            views.append(View(x,z,grid))
        return views

    def merge_query(self,x,reference=None):
        """Preserve the original GEMM shape. Replace only query placeholders."""
        if reference is None or not self.pair_native:
            return self.merger(x)
        z = self.merger(torch.cat([x,reference.before],dim=0))
        return z[:len(x)//4]

    @torch.no_grad()
    def context(self, batch, views):
        """Construct the same multimodal embeddings and M-RoPE as the native forward."""
        seen = batch.image_grid_thw.tolist()
        if seen != [list(v.grid) for v in views] or batch.input_ids.size(0) != 1:
            raise ValueError("One prompt, same grid, query first")
        ids = batch.input_ids
        positions, _ = self.model.model.get_rope_index(
            ids, mm_token_type_ids=batch.mm_token_type_ids, image_grid_thw=batch.image_grid_thw,
            attention_mask=batch.attention_mask)
        merged = torch.cat([v.after for v in views])
        ids_image = torch.where(ids[0] == self.image_id)[0]
        if len(ids_image) != len(merged):
            raise ValueError("Wrong number of placeholders")
        embeddings = self.model.get_input_embeddings()(ids)
        embeddings[0, ids_image] = merged.to(embeddings)
        return Context(embeddings, positions, batch.attention_mask, ids_image[:len(views[0].after)])

    def forward(self, ctx, query=None):
        """Return full vocabulary logits for the first answer token only."""
        emb = ctx.embeddings
        if query is not None:
            if query.shape != (len(ctx.indexes), self.out):
                raise ValueError("Only whole query groups may be replaced")
            emb = emb.index_copy(1, ctx.indexes, query[None].to(emb))
        return self.model(inputs_embeds=emb, position_ids=ctx.positions,
                          attention_mask=ctx.attention, use_cache=False,
                          logits_to_keep=1, return_dict=True).logits[0, -1].float()

    @torch.no_grad()
    def forward_variants(self, ctx, queries):
        """Same prompt, different query edits. No padding or KV-cache sharing."""
        size = len(queries)
        if size < 1 or any(z.shape!=(len(ctx.indexes),self.out) for z in queries):
            raise ValueError("Expected a nonempty list of equally shaped query updates")
        if size==1:
            return self.forward(ctx,queries[0])[None]
        if ctx.positions.ndim!=3 or ctx.positions.shape[1]!=1 or ctx.attention.size(0)!=1:
            raise ValueError("One base prompt required for batched interventions")
        emb = ctx.embeddings.expand(size,-1,-1).index_copy(
            1,ctx.indexes,torch.stack(queries).to(ctx.embeddings))
        pos = ctx.positions.expand(-1,size,-1).contiguous()
        mask = ctx.attention.expand(size,-1).contiguous()
        return self.model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False,
                          logits_to_keep=1,return_dict=True).logits[:,-1].float()

    @torch.no_grad()
    def reference_check(self, batch, ctx, view, reference=None):
        direct = self.model(**batch, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1].float()
        z = self.merge_query(view.before,reference)
        merger_error = float((z.float()-view.after.float()).abs().max())
        replay = self.forward(ctx, z)
        ab = [self.letters["A"], self.letters["B"]]
        diff = (direct-replay).abs()
        rel = (direct-replay).norm()/direct.norm().clamp_min(1e-7)
        # Same tolerance for 0/1-shot. Do not mask failed paired reconstruction.
        tol = 2e-4 if view.before.dtype == torch.float32 else 0.035
        if not (rel <= tol and torch.isfinite(diff).all()):
            raise ValueError(f"Reference check failed, relative error {float(rel)}, "
                             f"merger max {merger_error}, AB max {float(diff[ab].max())}")
        return {"relative_logit_error":float(rel), "max_error":float(diff.max()),
                "merger_max_error":merger_error,
                "ab_max_error":float(diff[ab].max()), "exact_top1":bool(direct.argmax()==replay.argmax())}

    def score(self, logits, letters="AB"):
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite decoder logits")
        keys = list(letters)
        ids = [self.letters[k] for k in keys]
        values = logits[ids].detach().cpu()
        top = int(logits.argmax())
        return {"choice":keys[int(values.argmax())], "top1":keys[ids.index(top)] if top in ids else None,
                "first_token_id":top,
                "logits":dict(zip(keys, values.tolist())),
                "option_mass":float(logits.detach().softmax(-1)[ids].sum())}
