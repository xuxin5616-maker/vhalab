"""Local, bounded updates in a labeled, frozen post-connector representation.

The readout is a surrogate trained on source RGB, not an LM or a ground-truth
anomaly probability. Test with another reader, independent images and real QA.
"""
from contextlib import contextmanager
import math

import torch
from torch import nn
import torch.nn.functional as F


class ProjectedEvidence(nn.Module):
    """Write ordered patch evidence in projected tokens without changing length.

    x: [groups,pack,vision_width] input to the frozen projector or merger.
    z: [groups,language_width] actual output before insertion of special tokens.
    h: [groups,pack,patch**2+1] registered raw score cells plus valid fraction.
    axes: [pack,language_width] source-only RGB concept classifier weights.
    All four slot directions are used jointly for a 2x2 merger.
    """
    def __init__(self, axes, patch, width=1152, rank=32, budget=0.05, ridge=0.01, mode="fixed"):
        super().__init__()
        if axes.ndim != 2 or axes.shape[0] not in (1, 4) or not torch.isfinite(axes).all():
            raise ValueError("Expected 1 or 4 finite, ordered directions")
        if not 0 < budget < 1 or ridge <= 0 or mode not in ("fixed", "gate", "gate6", "mean"):
            raise ValueError("Invalid projected writer configuration")
        self.mode = mode
        self.patch = patch
        self.width = width
        self.pack, self.out = axes.shape
        self.budget, self.ridge = budget, ridge
        centered = axes.detach().float() - axes.detach().float().mean(-1, keepdim=True)
        if (centered.norm(dim=-1) < 1e-8).any():
            raise ValueError("Degenerate direction")
        self.register_buffer("axes", centered)
        if mode in ("gate", "gate6"):
            self.heat = nn.Linear(6 if mode == "gate6" else patch*patch, rank)
            self.look = nn.Linear(width, rank)
            self.gain = nn.Linear(3*rank, 1, bias=False)
            nn.init.zeros_(self.gain.weight)

    def desired(self, x, h, stats=None):
        if (x.shape != (*h.shape[:-1], self.width) or x.ndim != 3 or x.shape[1] != self.pack
                or h.size(-1) != self.patch**2+1):
            raise ValueError("Mismatched visual groups and raw heatmap patches")
        patch, coverage = h[..., :-1].float(), h[..., -1].float()
        # pixels() substitutes 0.5 for the uncovered area. Undo that for
        # the mean only. Empty patches receive zero evidence.
        s = 0.5 + (patch.mean(-1)-0.5)/coverage.clamp_min(1e-6)
        prior = torch.logit(s.clamp(0, 1), eps=1e-5) * (coverage > 0)
        if self.mode == "mean":
            denom = (coverage > 0).sum(-1, keepdim=True).clamp_min(1)
            return prior.sum(-1, keepdim=True)/denom * (coverage > 0)
        if self.mode in ("gate", "gate6"):
            if self.mode == "gate6":
                if stats is None or stats.shape != (*h.shape[:-1], 6):
                    raise ValueError("gate6 requires registered six statistics")
                patch = stats.float()
            e = torch.tanh(self.heat(patch-0.5))
            v = torch.tanh(self.look(F.layer_norm(x.float(), (self.width,))))
            g = self.gain(torch.cat((e, v, e*v), -1)).squeeze(-1)
            prior = prior*(1+torch.tanh(g))
        return prior

    def displacement(self, normalized, delta):
        """Damped least squares on the centered LayerNorm tangent space.

        No [D,D] matrix is built. Only 1x1 or 4x4 systems are solved per group.
        Returns the capped displacement in standardized channel units.
        """
        a, z = self.axes.float(), normalized.float()
        if z.ndim != 2 or z.shape[-1] != self.out or delta.shape != (len(z), self.pack):
            raise ValueError("Mismatched evidence or connector shape")
        az = F.linear(z, a)
        gram = a @ a.T
        zz = z.square().sum(-1, keepdim=True).clamp_min(1e-8)
        local = gram[None] - (az[..., :, None] * az[..., None, :])/zz[..., None]
        penalty = self.ridge*gram.diagonal().mean()
        system = local + torch.eye(self.pack, device=z.device)*penalty
        coef = torch.linalg.solve(system, delta.float().unsqueeze(-1)).squeeze(-1)
        change = coef @ a - (coef*az).sum(-1, keepdim=True)/zz*z
        limit = self.budget*math.sqrt(self.out)
        return change*(limit/change.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)

    def forward(self, z, x, h, stats=None, present=True):
        if not present:
            return z
        # Never run the 4x4 solve in reduced precision, even inside autocast.
        with torch.autocast(device_type=z.device.type, enabled=False):
            target = self.desired(x, h, stats)
            raw = z.float()
            centered = raw-raw.mean(-1, keepdim=True)
            sigma = centered.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
            add = self.displacement(centered/sigma, target)
            return z + (sigma*add).to(z)


@contextmanager
def post_fusion(connector, writer, desc, stats=None):
    """Apply a trained writer only to one batched eager forward.

    The hook uses the actual connector input and output. No wrapping of an LM,
    no permanent monkeypatch, no new image placeholder and no change to RoPE.
    Disable checkpoint re-entry and concurrent forwards on this module.
    """
    used = False

    def apply(module, args, kwargs, output):
        nonlocal used
        if used:
            raise RuntimeError("Expected one visual call, not multiple images in separate calls")
        used = True
        x = args[0] if args else kwargs.get("x", kwargs.get("input", kwargs.get("hidden_states")))
        if not torch.is_tensor(x) or x.shape[:-1] != desc.shape[:-1] or x.size(-2) % writer.pack:
            raise ValueError("Mismatched descriptor shape at vision connector")
        expected = (*desc.shape[:-2], desc.size(-2)//writer.pack, writer.out)
        if not torch.is_tensor(output) or output.shape != expected:
            raise ValueError("Connector output width or grouping mismatch")
        if stats is not None and stats.shape != (*desc.shape[:-1], 6):
            raise ValueError("Mismatched statistics")
        h = desc.reshape(-1, writer.pack, desc.size(-1)).to(output.device)
        six = None if stats is None else stats.reshape(-1, writer.pack, 6).to(output.device)
        z = writer(output.reshape(-1, writer.out), x.reshape(-1, writer.pack, writer.width), h, six)
        return z.reshape_as(output)

    handle = connector.register_forward_hook(apply, with_kwargs=True)
    try:
        yield
        if not used:
            raise RuntimeError("No connector call observed. Check the model path or cached input")
    finally:
        handle.remove()
