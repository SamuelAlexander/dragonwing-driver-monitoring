"""My brand (v4, petrol and copper, since 2026-12-14) for the media renderers, imported live
from my brand files, which aren't in this repo: the tokens (colours, the mark), grounds, layouts and fine.py
(everything drawn on footage). The board app (dms_app.py, hud.py) never needs it.

    from brand_v4 import T, F, L, ground, draw_driver, brand_chart
    canvas = ground((1440, 1080))                 # a brand ground, never over footage
    tile = draw_driver(tile, sc, s=0.9)           # the app's scene on a footage tile

draw_driver() draws one frame of the app's scene (scene.py, the same dict hud.py draws on the
board) with fine.Overlay, in the brand's states (amber while a timer runs, red once the app
raises an alert, one solid chip a frame):
  - the face box: azure; amber while the head-away or eyes-closed timer runs; red (1.5 x the
    stroke) while a face alert is up (distraction, microsleep, sleep, unresponsive)
  - the eye landmarks: a bone hairline round each eye (left out while the eyes can't be read)
  - the phone box: amber, since a phone in view runs the phone timer; red once phone use fired
  - each alert reds only its own box (the face box for distraction, microsleep, sleep and
    unresponsive; the phone box for phone use, the face box keeping its own state); with that
    box out of view the alert's chip becomes the frame's headline
  - labels on ink plates, flush on their box: the running timer in amber figures, "Eyes not
    visible" while the sunglasses notice is up, and the alert as the one solid chip; the
    phone box's label never covers the face box (_phone_chip)
  - headline=True: the state goes in the frame's one headline instead (the running timer, or
    "Attentive"), placed where the frame is empty; an alert's chip stays on its box

The folder is $STUDIO/brand (STUDIO defaults to ~/Projects/studio; BRAND_DIR names the brand
folder itself). Without it the media renderers stop with a message.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw


def _brand_dir() -> str:
    d = os.environ.get("BRAND_DIR") or os.path.join(
        os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")), "brand")
    if not os.path.isfile(os.path.join(d, "tokens.py")):
        raise SystemExit(f"brand_v4: no brand folder at {d} (set STUDIO or BRAND_DIR)")
    return d


sys.path.insert(0, _brand_dir())
import fine as F  # noqa: E402
import layouts as L  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402

SEED = 11           # one per project: slides the grounds' lights along their edges

INK, PETROL, LINE, HAZE, TEXT, TEXT_2, ACCENT = T.INK, T.PETROL, T.LINE, T.HAZE, T.TEXT, T.TEXT_2, T.ACCENT
AZURE, PINK, SEEN = F.AZURE, F.PINK, F.SEEN
WARN, ALERT, ALERT_FILL, OK = T.WARN, T.ALERT, T.ALERT_FILL, T.OK

ALERT_NAME = {"unresponsive": "Driver unresponsive", "sleep": "Sleep: wake up", "microsleep": "Microsleep",
              "distraction": "Eyes on the road", "phone": "Phone use"}      # hud.py's banner words
FACE_ALERTS = ("unresponsive", "sleep", "microsleep", "distraction")
EYES = ((36, 37, 38, 39, 40, 41), (42, 43, 44, 45, 46, 47))

_GROUND: dict = {}


def ground(size, name: str = "low") -> Image.Image:
    """A brand ground (never over footage): a fresh Pillow RGB copy, cached per size."""
    key = (tuple(size), name)
    if key not in _GROUND:
        _GROUND[key] = T.ground(tuple(size), name, seed=SEED).convert("RGB")
    return _GROUND[key].copy()


def mark(img: Image.Image, right: float, bottom: float) -> None:
    """The mark on a brand ground: bone at 85 %, 3.5 % of the short side, its right edge and
    bottom on the layout's margins."""
    T.paste_mark(img, right, bottom, "r")


def _xywh(b):
    return (b[0], b[1], b[2] - b[0], b[3] - b[1])


def timer_parts(sc):
    """The running timer as plate parts (amber figures), or None."""
    lim = sc["limits"]
    if sc["closed_s"] > 0:
        return [("Eyes closed", "SemiBold", TEXT), (f"{sc['closed_s']:.1f} / {lim['closed']:.1f} s", "Bold", WARN)]
    if sc["away_s"] > 0:
        return [("Head away", "SemiBold", TEXT), (f"{sc['away_s']:.1f} / {lim['away']:.1f} s", "Bold", WARN)]
    return None


def draw_driver(img: Image.Image, sc: dict, s: float, labels: bool = True, headline: bool = False,
                phone_counting: bool | None = None, clear=(), quiet: bool = False) -> Image.Image:
    """The app's scene on a footage tile (Pillow RGB; sc in the tile's px, boxes x1, y1, x2, y2).
    s: the stroke scale (1.0 = the brand's sizes per 1600 px). phone_counting: the phone timer
    grew on this frame (None: a phone box in view means it runs). clear: (x, y, w, h) rects
    no headline may touch (the 9:16 platform bars). quiet: only the alert's chip is labelled
    (small tiles in a grid, where every plate would cover a face)."""
    o = F.Overlay(img, s=s)
    for r in clear:
        o.keep_clear(r)
    alerts = [a for a in sc.get("alerts", []) if a in ALERT_NAME]
    face_alert = next((a for a in alerts if a in FACE_ALERTS), None)
    phone_alert = "phone" in alerts
    face, phone = sc.get("face"), sc.get("phone")
    timer = timer_parts(sc)
    if face:
        o.box(_xywh(face), ALERT if face_alert else (WARN if timer else AZURE))
        if sc.get("eyes_available", True) and len(sc.get("eyes", [])) == 12:
            pts = sc["eyes"]
            for eye in EYES:
                ring = [pts[k - 36] for k in eye]
                o.path(ring + ring[:1], SEEN, px=F.HAIR, busy=False)
    if phone:
        o.box(_xywh(phone), ALERT if phone_alert else WARN)
    if not labels:
        return o.render()
    off = F.BOX / 2 * o.s
    chip_on = None
    if alerts:
        kind = alerts[0]
        chip_on = phone if kind == "phone" else face     # an alert sits only on its own box, the red one
        parts = [(ALERT_NAME[kind], "Bold", INK)]
        if chip_on is None:
            o.headline(parts, solid=ALERT)               # its box is out of view: the frame's headline
        elif chip_on is phone:
            _phone_chip(o, phone, face, parts, solid=ALERT, size=F.HEAD)
        else:
            b = _xywh(chip_on)
            o.chip(b[0] - off, b[1] - off, parts, solid=ALERT, size=F.HEAD, box=b)
    elif headline:
        p = timer
        if p is None and phone and (phone_counting if phone_counting is not None else True):
            p = [("Phone", "SemiBold", TEXT), (f"{sc['phone_s']:.1f} / {sc['limits']['phone']:.0f} s", "Bold", WARN)]
        if p is None:
            p = [("Eyes not visible", "SemiBold", TEXT)] if not sc.get("eyes_available", True) else \
                [("Attentive", "SemiBold", TEXT)]
        o.headline(p, near=[_xywh(face)] if face else None)
    if headline or quiet:
        return o.render()
    if face and chip_on is not face:
        b = _xywh(face)
        p = timer or ([("Eyes not visible", "SemiBold", TEXT)] if not sc.get("eyes_available", True) else None)
        if p:
            o.chip(b[0] - off, b[1] - off, p, box=b)
    if phone and chip_on is not phone:
        _phone_chip(o, phone, face, [("Phone", "SemiBold", TEXT), (f"{sc['phone_s']:.1f} s", "Bold", WARN)])
    return o.render()


def _phone_chip(o, phone, face, parts, solid=None, size=F.LABEL) -> None:
    """The phone box's label, kept off the face: flush on the phone box's top-left corner as
    usual, but when that would cover the face box (a phone held at the cheek puts that corner
    inside it), the first of top-right, under, right of (top or bottom aligned) and left of the
    phone box that keeps out of the face rectangle and inside the frame; failing that, the
    alert's chip becomes the frame's headline (placed off every box), and a plain label takes
    the place that covers the least of the face."""
    off = F.BOX / 2 * o.s
    b = _xywh(phone)
    if face is None:
        o.chip(b[0] - off, b[1] - off, parts, solid=solid, size=size, box=b)
        return
    w, h, *_ = o._size(F.Overlay._parts(parts), round(size * o.s), None)
    bx, by, bw, bh = o._b(b)
    fx, fy, fw, fh = o._b(_xywh(face))
    g = off + F.TAB_CLEAR * o.s                       # the face box's stroke and its clearance

    def over(x, y):                                   # area of the label inside the grown face box
        ix = min(x + w, fx + fw + g) - max(x, fx - g)
        iy = min(y + h, fy + fh + g) - max(y, fy - g)
        return max(0, ix) * max(0, iy)

    def inside(x, y):
        return x >= 0 and y >= 0 and x + w <= o.W and y + h <= o.H
    first = (bx - off, by - off - h)
    if over(*first) == 0:
        o.chip(b[0] - off, b[1] - off, parts, solid=solid, size=size, box=b)
        return
    cands = [(bx + bw + off - w, by - off - h), (bx - off, by + bh + off),
             (bx + bw + off, by - off), (bx + bw + off, by + bh + off - h),
             (bx - off - w, by - off), (bx - off - w, by + bh + off - h), first]
    fits = [c for c in cands if inside(*c)] or cands
    x, y = min(fits, key=lambda c: (over(*c), fits.index(c)))
    if over(x, y) and solid is not None:          # the alert can't sit by its box clear of the face:
        o.headline(parts, solid=solid, size=size, near=[b])   # the frame's headline, near the red box
        return
    o.chip(x + o.ox, y + o.oy, parts, solid=solid, size=size, under=True)


# ---------------------------------------------------------------- charts
CHART = (1600, 900)
PT = 72 / 100                       # matplotlib points per px at dpi 100


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for w in ("SemiBold", "Bold", "ExtraBold"):
        font_manager.fontManager.addfont(T.FONT[w])
    plt.rcParams.update({"font.family": "Montserrat", "font.weight": "semibold"})
    return plt


def hexc(rgb) -> str:
    return T.hexcode(tuple(rgb))


def tick_size() -> float:
    return L.CHART_TICK * PT * 0.8


def brand_chart(out: str, title: str, caption: str, foot, plot, size=CHART, left: int = 150,
                bottom_pad: int = 110, right: int = 30, top_pad: int = 10, grid: str = "y") -> None:
    """A README chart on the brand's low ground: layouts' chart head (a 56 px statement and its
    caption) and footnote (under a hairline, the mark on it); plot(fig, ax) draws the data into
    a transparent matplotlib axes set between them. left / bottom_pad / right: px kept for the
    tick labels and the axis names."""
    W, H = size
    img = ground(size, "low")
    d = ImageDraw.Draw(img)
    p = L.pal()
    m = round(W * 0.0525)
    top = L._chart_head(d, W, H, m, None, [title], caption, p)
    hair_y, fy = L._chart_foot(d, W, H, m, foot, p)
    x0, y0, x1, y1 = m, round(top + 34), W - m, round(hair_y - 16)
    plt = mpl()
    fig = plt.figure(figsize=((x1 - x0) / 100, (y1 - y0) / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([left / (x1 - x0), bottom_pad / (y1 - y0),
                       1 - (left + right) / (x1 - x0), 1 - (bottom_pad + top_pad) / (y1 - y0)])
    ax.set_facecolor("none")
    for k, sp in ax.spines.items():
        sp.set_visible(k == "bottom")
        sp.set_color(hexc(HAZE))
    ax.tick_params(colors=hexc(TEXT_2), labelsize=tick_size(), length=0, pad=12)
    if grid:
        ax.grid(axis=grid, color=hexc(LINE), lw=1)
    ax.set_axisbelow(True)
    plot(fig, ax)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=100)
    plt.close(fig)
    layer = Image.open(buf).convert("RGBA")
    img = img.convert("RGBA")
    img.alpha_composite(layer, (x0, y0))
    img = img.convert("RGB")
    L._sheet_mark(img, W, m, fy, False)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    img.save(out, optimize=True)
    print(out)


def axis_name(ax, text: str, which: str) -> None:
    kw = dict(color=hexc(TEXT_2), fontsize=tick_size())
    (ax.set_xlabel if which == "x" else ax.set_ylabel)(text, labelpad=14, **kw)


def to_bgr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))[:, :, ::-1].copy()


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
