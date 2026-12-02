"""Product photos for the 3D generator: cut-outs first, and lamp cords taken out.

A listing's first photo is often a styled room shot. The generator then builds whatever stands with
the product (a cord across the dresser, a vase), and the size gate fails or passes something too wide.
Most listings also carry a cut-out on white further down the gallery; that is the photo to use.

Lamp cut-outs still show the cord trailing from the base. It widens the model (the Rye table lamp's
cord ran 20% past its shade), so below the shade only the base's own span is kept.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

LAMP_CATEGORIES = {"lamp", "table lamp", "floor lamp", "desk lamp"}


def is_cutout(image: bytes) -> bool:
    """A product on a plain light background: the border is near-uniform and bright."""
    from PIL import Image

    im = Image.open(io.BytesIO(image)).convert("RGB")
    im.thumbnail((128, 128))
    a = np.asarray(im, dtype=float)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return bool((border.std(axis=0) < 6).all() and border.mean() > 225)


def cutouts_first(urls: list[str], fetch) -> list[str]:
    """`urls` with the cut-outs moved to the front, each group in listing order. Unreadable ones go last."""
    cut, other, bad = [], [], []
    for u in urls:
        try:
            (cut if is_cutout(fetch(u)) else other).append(u)
        except Exception:
            bad.append(u)
    return cut + other + bad


def strip_lamp_cord(image: bytes, background: int = 235) -> bytes | None:
    """PNG bytes of a lamp cut-out without the cord that trails sideways from its base, or None if
    nothing was taken out (not a cut-out of one standing lamp, or no cord).

    Below the shade (the rows where the lamp is wide), a lamp is its stem and its base, which sits
    centred on the stem. Anything there that reaches further from the stem than the base does on its
    other side is the cord; it is painted with the background.
    """
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB")).copy()
    dark = rgb.mean(axis=2) < background
    ys, _ = np.nonzero(dark)
    if len(ys) < 100:
        return None
    top, bottom = int(ys.min()), int(ys.max())
    h = bottom - top
    widths = dark.sum(axis=1)
    wide = widths > 0.5 * widths.max()
    shade_end = top + int(np.argmax(wide[top:]))  # first wide row: the shade
    while shade_end < bottom and widths[shade_end] > 0.15 * widths.max():
        shade_end += 1
    if shade_end >= bottom - 2:
        return None
    mid = (shade_end + bottom) // 2
    stem_cols = np.nonzero(dark[mid])[0]
    if len(stem_cols) == 0:
        return None
    stem = int(np.median(stem_cols))
    foot = dark[bottom - max(2, int(0.03 * h)):bottom + 1].any(axis=0)  # the lowest rows: base and cord
    if not foot[stem]:
        return None
    left = right = stem
    while left > 0 and foot[left - 1]:
        left -= 1
    while right < foot.size - 1 and foot[right + 1]:
        right += 1
    half = min(stem - left, right - stem)  # the base is round about the stem; the cord makes one side longer
    lo, hi = max(0, stem - half - 6), min(rgb.shape[1], stem + half + 7)
    below = dark[shade_end:]
    outside = np.ones(below.shape[1], bool)
    outside[lo:hi] = False
    if below[:, outside].sum() < 20:
        return None
    region = rgb[shade_end:]
    region[:, outside] = 255
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG")
    return out.getvalue()


def lamp_source(url: str, fetch, root: Path) -> str | None:
    """A cord-free copy of a lamp photo, saved under `root` at a path fixed by the URL (so a batch
    prefetch and the import that follows use the same file and Idol's cache), or None to use `url`."""
    import hashlib

    dest = Path(root) / (hashlib.sha1(url.encode()).hexdigest()[:16] + "-nocord.png")
    if dest.exists():
        return str(dest)
    cleaned = strip_lamp_cord(fetch(url))
    if not cleaned:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(cleaned)
    return str(dest)


__all__ = ["LAMP_CATEGORIES", "cutouts_first", "is_cutout", "lamp_source", "strip_lamp_cord"]
