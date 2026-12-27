"""Scoped eager-PyTorch fusion for a single vision pass, without editing vendor code.

The adapter is owned by the caller. Keep its parameters in the optimizer and save
them separately. Do not enable reentrant vision checkpointing or concurrent
requests when using module hooks. No vLLM integration is implied.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from alignment import alignment_loss, value_loss


@dataclass
class Capture:
    patches: int = 0
    projected: torch.Tensor = None


@contextmanager
def fused_pass(blocks, connector, writer, desc, *, remaining=0, pack=1, present=True):
    """Insert before the connector or before the last k vision blocks.

    OneVision: connector=mm_projector, desc=[views,729,K], pack=1.
    Qwen3.5: connector=visual.merger, desc=[sum_patches,K], pack=4.
    K is the writer's input width (6 for statistics, p*p+1 for the learned encoder).
    Freeze the backbone, but keep gradients enabled through the writer and tail.
    """
    if not 0 <= remaining <= len(blocks) or pack not in (1, 4):
        raise ValueError("Invalid tap or merge factor")
    if desc.ndim not in (2, 3) or desc.size(-1) != getattr(writer, "input_width", 6) or desc.shape[-2] % pack:
        raise ValueError("Incomplete descriptor groups")
    capture = Capture()
    target = blocks[-remaining] if remaining else connector

    def insert(module, args, kwargs):
        if capture.patches:
            raise RuntimeError("Expected one batched vision call, got a repeated invocation")
        key = next((k for k in ("hidden_states", "x", "input") if k in kwargs), None)
        x = args[0] if args else kwargs.get(key)
        if not torch.is_tensor(x) or x.shape[:-1] != desc.shape[:-1]:
            raise ValueError("Wrong descriptor order, view count, or patch count")
        capture.patches = x.numel()//x.size(-1)
        y = writer(x, desc, present=present)
        if y.shape != x.shape or y.device != x.device or y.dtype != x.dtype:
            raise ValueError("Writer must preserve tensor shape, device and dtype")
        if args:
            return (y, *args[1:]), kwargs
        return args, dict(kwargs, **{key: y})

    def collect(module, args, output):
        if not capture.patches or capture.projected is not None or not torch.is_tensor(output):
            raise RuntimeError("The connector must be called once after the writer")
        shape = (*desc.shape[:-2], desc.shape[-2]//pack)
        if output.shape[:-1] != shape:
            raise ValueError("Expected one token per ordered group before packing or unpadding")
        capture.projected = output

    pre = target.register_forward_pre_hook(insert, with_kwargs=True)
    try:
        post = connector.register_forward_hook(collect)
        try:
            yield capture
            if capture.projected is None:
                raise RuntimeError("No visual output. Check the model path, image and KV cache")
        finally:
            post.remove()
    finally:
        pre.remove()


def auxiliary_losses(read, base, alternate, desc, alternate_desc, *, mean=0., std=1.):
    """Read from actual projected visual tokens. Never pass GT masks as descriptor input.

    Return separate value and displacement losses so their weights can be ablated.
    Both views must have identical geometry. Any calibration uses training RGB only.
    """
    if desc.shape[-1] != 6 or alternate_desc.shape[-1] != 6:
        raise ValueError("Score-recovery diagnostics expect evidence(), not semantic maps")
    if desc.shape != alternate_desc.shape or not torch.equal(desc[..., 5], alternate_desc[..., 5]):
        raise ValueError("Use the same crop and coverage for both score maps")
    if base.projected is None or alternate.projected is None:
        raise ValueError("Run both forwards first")
    if base.projected.shape != alternate.projected.shape:
        raise ValueError("Inconsistent visual outputs")
    def norm(z):
        mu = torch.as_tensor(mean, dtype=torch.float32, device=z.device)
        scale = torch.as_tensor(std, dtype=torch.float32, device=z.device)
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Training scale must be finite and positive")
        return (z.float().reshape(-1, z.size(-1))-mu)/scale
    z, za = norm(base.projected), norm(alternate.projected)
    ok = desc[..., 5].reshape(-1) > 0
    s, sa = desc[..., 4].reshape(-1), alternate_desc[..., 4].reshape(-1)
    value = (value_loss(read, z, s, ok) + value_loss(read, za, sa, ok))/2
    change = alignment_loss(read, z, za, s, sa, ok)
    return value, change
