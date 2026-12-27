"""The small corner mark on everything this project publishes.

Copied from my brand files (tokens.py, paste_bug) so the board app stands
alone: the mark bottom-right at 3.5 % of the image height, 35 %, white or black by the corner.
One mark per image. The 3 % pattern is retired (brand v4); on a brand ground the media
renderers place the mark with the studio's tokens.paste_mark (brand_v4.py).

    from brandmark import mark_file, mark_bgr
    mark_file("results/visuals/chart.png")       # a saved PNG
    frame = mark_bgr(frame)                       # an OpenCV frame before it is written
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "brand")


def bug_rgba(W: int, H: int, frac=0.035, alpha=0.35, margin=0.03, colour="white"):
    """The placed mark for a W x H frame: (x, y, RGBA array) with straight alpha."""
    mark_h = frac * H
    size = max(8, round(mark_h / 0.8935))     # the PNG is square, the mark 89.35 % of its side
    mark_w = mark_h * 104 / 117.779
    cx = W - margin * H - mark_w / 2
    top = H - margin * H - mark_h - (size - mark_h) / 2
    mark = Image.open(os.path.join(ASSETS, f"sam-mark-{colour}-512.png")).convert("RGBA")
    mark = mark.resize((size, size), Image.LANCZOS)
    mark.putalpha(mark.getchannel("A").point(lambda a: round(a * max(0.0, alpha))))
    return round(cx - size / 2), round(top), np.asarray(mark)


def bug_box(W, H, frac=0.035, margin=0.03):
    """Where the mark's ink sits in a W x H frame: (x1, y1, x2, y2)."""
    mark_h = frac * H
    mark_w = mark_h * 104 / 117.779
    x2, y2 = W - margin * H, H - margin * H
    return round(x2 - mark_w), round(y2 - mark_h), round(x2), round(y2)


def corner_luma(img: Image.Image, frac=0.035, margin=0.03) -> float:
    """Mean luma (0 to 1) of what the mark would sit on."""
    from PIL import ImageStat
    return ImageStat.Stat(img.convert("L").crop(bug_box(*img.size, frac, margin))).mean[0] / 255


def paste_bug(img: Image.Image, frac=0.035, alpha=0.35, margin=0.03, colour="auto") -> Image.Image:
    """The mark bottom-right on a Pillow RGB image (studio tokens.paste_bug, cce2242): colour
    "auto" is white over a dark corner and black over a light one (luma above 0.6); a number
    from 0 to 1 blends them (0 white, 1 black), as BugShade gives per video frame."""
    if colour == "auto":
        colour = "black" if corner_luma(img, frac, margin) > 0.6 else "white"
    if isinstance(colour, (int, float)):
        w = min(1.0, max(0.0, float(colour)))
        if w < 1:
            paste_bug(img, frac, alpha * (1 - w), margin, "white")
        if w > 0:
            paste_bug(img, frac, alpha * w, margin, "black")
        return img
    x, y, rgba = bug_rgba(*img.size, frac=frac, alpha=alpha, margin=margin, colour=colour)
    mark = Image.fromarray(rgba, "RGBA")
    img.paste(mark, (x, y), mark)
    return img


class BugShade:
    """The mark's colour for video, so it never flickers: flips to black only above luma 0.65,
    back to white only below 0.55, easing over `frames` frames. reset() at a cut."""

    def __init__(self, frames=12, frac=0.035, margin=0.03):
        self.frames, self.frac, self.margin = frames, frac, margin
        self.reset()

    def reset(self):
        self.target = self.weight = None

    def __call__(self, img: Image.Image) -> float:
        luma = corner_luma(img, self.frac, self.margin)
        if self.target is None:
            self.target = self.weight = 1.0 if luma > 0.6 else 0.0
        elif self.target == 0.0 and luma > 0.65:
            self.target = 1.0
        elif self.target == 1.0 and luma < 0.55:
            self.target = 0.0
        step = 1.0 / max(1, self.frames)
        self.weight += max(-step, min(step, self.target - self.weight))
        return self.weight


def paste_pattern(img: Image.Image, box=None, scale=None) -> Image.Image:
    """The 3 % pattern, retired with brand v4 (14 Dec 2026): returns img unchanged."""
    return img


def mark_bgr(frame: np.ndarray, shade: BugShade | None = None, **kw) -> np.ndarray:
    """The mark on an OpenCV BGR frame; returns a new frame. Pass one BugShade per video."""
    img = Image.fromarray(frame[:, :, ::-1].copy())
    if shade is not None:
        kw["colour"] = shade(img)
    return np.asarray(paste_bug(img, **kw))[:, :, ::-1].copy()


def mark_file(path: str, **kw) -> None:
    """The mark on a saved image, in place."""
    img = Image.open(path).convert("RGB")
    paste_bug(img, **kw).save(path)
