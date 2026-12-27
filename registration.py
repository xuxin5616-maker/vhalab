"""Map a detector grid through the *same* spatial views as the RGB processor.

Sizes are (width, height). Boxes are (left, top, right, bottom) in original-image
pixel-edge coordinates. Source cells are treated as area samples, not points.
"""
import math
import torch

from alignment import evidence


def letterbox_box(original_size, canvas_size, content_box):
    """Original-space footprint of a padded detector or RGB canvas.

    Supply the actual box occupied by the resized image on that canvas. Pass
    the result as source_box to undo detector padding without guessing rounding.
    """
    w, h = original_size
    cw, ch = canvas_size
    left, top, right, bottom = content_box
    if min(w, h) <= 0 or not (0 <= left < right <= cw and 0 <= top < bottom <= ch):
        raise ValueError("Invalid canvas or content box")
    sx, sy = w/(right-left), h/(bottom-top)
    return -left*sx, -top*sy, (cw-left)*sx, (ch-top)*sy


def _integrate_axis(values, dim, src, dst, extent, n):
    """Integrate a piecewise-constant signal between the target pixel edges."""
    start, end = src
    a, b = dst
    cells = values.size(dim)
    if not all(math.isfinite(v) for v in (start, end, a, b)) or start >= end or a >= b:
        raise ValueError("Use positive, axis-aligned boxes in the original image frame")
    edges = torch.linspace(a, b, n+1, device=values.device, dtype=torch.float64)
    coords = ((edges.clamp(0, extent)-start)*(cells/(end-start))).clamp(0, cells)
    index = coords.floor().long().clamp_max(cells-1)
    widths = [1]*values.ndim
    widths[dim] = n+1
    fraction = (coords-index).view(widths)
    integral = values.cumsum(dim) - values
    at = integral.index_select(dim, index) + fraction*values.index_select(dim, index)
    return at.diff(dim=dim) * ((end-start)*n/(cells*(b-a)))


def register(scores, original_size, view_size, *, source_box=None, view_box=None, valid=None):
    """Return aligned float scores and coverage. A missing view is not a zero map.

    By default both the score map and the destination cover the entire original.
    Pass a crop footprint as view_box for a fixed ROI. A detector's crop uses
    source_box instead. This function does not choose new crops from scores.
    """
    w, h = original_size
    width, height = view_size
    if min(w, h, width, height) <= 0 or scores.ndim != 2 or not scores.numel():
        raise ValueError("Pass a non-empty 2-D map and positive image/view sizes")
    if not scores.is_floating_point():
        raise TypeError("Pass calibrated float scores, not a colorized or integer map")
    if valid is None:
        valid = torch.ones_like(scores, dtype=torch.bool)
    if valid.shape != scores.shape or valid.dtype != torch.bool or valid.device != scores.device:
        raise ValueError("Detector validity must be a matched Boolean map")
    data = scores.double().masked_fill(~valid, 0.)
    if not ((data >= 0) & (data <= 1)).all():
        raise ValueError("Calibrate valid scores to [0,1] using fixed training statistics")
    src = (0, 0, w, h) if source_box is None else tuple(source_box)
    dst = (0, 0, w, h) if view_box is None else tuple(view_box)
    if len(src) != 4 or len(dst) != 4:
        raise ValueError("Expected (left,top,right,bottom)")
    fields = torch.stack((data, valid.double()))
    fields = _integrate_axis(fields, 2, src[0::2], dst[0::2], w, width)
    fields = _integrate_axis(fields, 1, src[1::2], dst[1::2], h, height)
    area = fields[1].clamp(0, 1)
    area = torch.where(area < 1e-9, 0., area)
    values = torch.where(area > 0, fields[0]/area.clamp_min(1e-12), 0.)
    return values.clamp(0, 1).float(), area.float()


def anyres_box(original_size, canvas_size):
    """Use the actual canvas selected by the LLaVA RGB branch, in (width, height)."""
    w, h = original_size
    cw, ch = canvas_size
    if min(w, h, cw, ch) <= 0:
        raise ValueError("Invalid size")
    if cw/w < ch/h:
        rw, rh = cw, min(math.ceil(h*(cw/w)), ch)
    else:
        rw, rh = min(math.ceil(w*(ch/h)), cw), ch
    left, top = (cw-rw)//2, (ch-rh)//2
    return letterbox_box(original_size, canvas_size, (left, top, left+rw, top+rh))


def onevision(scores, original_size, *, canvas_size=None, source_box=None, valid=None, dense=False):
    """Base then row-major tiles, before spatial unpad.

    Use dense=True for [views,729,197] (196 scores plus valid area). The
    statistics control returns [views,729,6]. In both cases the actual
    384px view is sampled before discarding the unembedded 6px border.
    """
    from semantic import pixels

    def make(view, coverage):
        if dense:
            return pixels(view,coverage,14,1)
        return evidence(view,coverage,14,1)[0]

    side = 384
    kwargs = dict(source_box=source_box, valid=valid)
    base, mask = register(scores, original_size, (side, side), **kwargs)
    result = [make(base, mask)]
    if canvas_size is not None:
        cw, ch = canvas_size
        if cw % side or ch % side:
            raise ValueError("Each AnyRes canvas dimension must be a multiple of 384")
        extent = anyres_box(original_size, canvas_size)
        canvas, coverage = register(scores, original_size, canvas_size, view_box=extent, **kwargs)
        for top in range(0, ch, side):
            for left in range(0, cw, side):
                region = (slice(top, top+side), slice(left, left+side))
                result.append(make(canvas[region], coverage[region]))
    return torch.stack(result)


def qwen(scores, original_size, grid_thw, *, source_box=None, valid=None, dense=False):
    """Use the actual smart-resized grid. dense=True returns N x (256+1)."""
    from semantic import pixels
    t, h, w = map(int, grid_thw)
    if t != 1 or h % 2 or w % 2:
        raise ValueError("Expected one still image with complete 2x2 merger groups")
    heat, coverage = register(scores, original_size, (w*16, h*16),
                              source_box=source_box, valid=valid)
    return pixels(heat,coverage,16,2) if dense else evidence(heat,coverage,16,2)[0]
