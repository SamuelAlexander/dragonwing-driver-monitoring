#!/usr/bin/env python3
"""Render the DMD media pieces in three shapes each: 4:3 (README), 4:5 (feeds), 9:16 (Reels).

Everything drawn comes from the board's per-frame CSVs (face box, landmarks, head pose,
face_attrib_net scores, YOLOX phone box), replayed through DriverMonitor with the tuned
thresholds below; the footage is the clips dmd_cut.py cut from DMD. Each shape is composed
on its own (tiles re-framed around the driver, captions moved), never letterboxed.

  v1  How it works       render_pipeline's four panels on a phone call (and a microsleep)
  v2  What the model sees the 128 x 128 crop face_attrib_net gets, its scores, the landmarks
  v3  Across drivers      a grid of drivers with the app's overlay
  v4  Drowsiness          face camera and a live strip: eye-closed score, eyes-closed timer
  v5  Phone use           face and body camera, the phone box and the 10-in-30 s counter
  v6  Failure cases       glasses read as sunglasses, head pose swinging, closures missed

    .venv/bin/python scripts/render_dmd_media.py --list
    .venv/bin/python scripts/render_dmd_media.py v5 v1
    .venv/bin/python scripts/render_dmd_media.py all          # every piece whose clips exist

Outputs media/dmd/<piece>-<shape>.mp4 (H.264, yuv420p, CRF 20, $FFMPEG or /opt/homebrew/bin/ffmpeg,
4 threads). Brand v4 (studio brand/, through brand_v4.py): the low ground behind the tiles,
the app's scene drawn with fine.Overlay (azure face box, amber while a timer runs, red and
one solid chip when an alert fires), the mark on the ground on the credit's baseline.
Numbers on screen are per-frame values from the CSV and thresholds from driver_state.Config.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brand_tokens as T                      # noqa: E402
import brand_v4 as B                          # noqa: E402  the studio brand: grounds, the mark, fine.Overlay
import render_pipeline as rp                  # noqa: E402
from clipcap import ClipCapture               # noqa: E402
from driver_state import DriverMonitor        # noqa: E402
from replay import parse_overrides, signals   # noqa: E402
from scene import scene                       # noqa: E402

DMD = os.path.expanduser("~/Datasets/driver-monitoring/dmd")
SRC = f"{DMD}/media_src"
OUT = os.path.join(HERE, "..", "media", "dmd")
FFMPEG = os.environ.get("FFMPEG", "/opt/homebrew/bin/ffmpeg")
STROKE = {"4x3": 0.9, "4x5": 0.8, "9x16": 1.0}   # fine.Overlay's scale per shape (the brand's sizes per 1600 px)
cv2.setNumThreads(4)
FONTS = os.path.join(HERE, "..", "assets", "fonts")
TUNED = ["eye_grace_s=0.2", "sunglasses_on_s=3.0", "eye_pitch_gate_up_deg=20"]
CREDIT = "Footage: Driver Monitoring Dataset (DMD), Vicomtech · dmd.vicomtech.org"

SHAPES = {"4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
SAFE = (60, 220, 940, 1480)          # 9:16 safe zone: x1, y1, x2, y2
IN = 24                              # text and the mark keep this far inside the zone
TX, TW, TB = SAFE[0] + IN, SAFE[2] - SAFE[0] - 2 * IN, SAFE[3] - IN   # 9:16 text x, width, bottom
G = 12                               # gap between tiles
MAX_S = 30.0                         # docs clips become README GIFs: 30 s at most, one idea each


def bgr(c):
    return c[2], c[1], c[0]


_fonts: dict = {}


def font(w, s):
    k = (w, int(s))
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{w}.ttf"), int(s))
    return _fonts[k]


# --------------------------------------------------------------------------- data
class Session:
    """One per-frame CSV replayed from its start (calibration and timers need the history)."""
    _cache: dict = {}

    def __init__(self, stem):
        self.stem = stem
        self.cfg = parse_overrides(TUNED)
        self.rows = list(csv.DictReader(open(f"{DMD}/frames/{stem}_frames.csv")))
        m = DriverMonitor(self.cfg)
        self.states, self.neutral = [], []
        for r in self.rows:
            self.states.append(m.update(signals(r)))
            self.neutral.append(m.neutral)
        self.events = m.events
        self.t = np.array([float(r["t_s"]) for r in self.rows])

    @classmethod
    def get(cls, stem):
        if stem not in cls._cache:
            cls._cache[stem] = cls(stem)
        return cls._cache[stem]

    def idx(self, t0, t1):
        return [i for i in range(len(self.rows)) if t0 <= self.t[i] <= t1]

    def event(self, kind, t0, t1):
        return next((e.t for e in self.events if e.kind == kind and t0 <= e.t <= t1), None)


def num(r, k):
    v = r.get(k)
    return float(v) if v not in ("", None) else None


_complete: dict = {}


def complete(p, a, b):
    """A clip still being written by dmd_cut.py has no moov atom yet, or too few frames."""
    import time
    if time.time() - os.path.getmtime(p) < 60:
        return False
    if p not in _complete:
        cap = cv2.VideoCapture(p)
        _complete[p] = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) >= (b - a + 1) - 2
        cap.release()
    return _complete[p]


def find_clip(stem, cam, fa, fb):
    for p in glob.glob(f"{SRC}/{stem}_f*-*_{cam}.mp4"):
        m = re.search(r"_f(\d+)-(\d+)_", os.path.basename(p))
        if int(m[1]) <= fa and fb <= int(m[2]) and complete(p, int(m[1]), int(m[2])):
            return p
    return None


class Reader:
    """Reads a cut clip forward by the session's frame numbers; `lag` shows frame n - lag."""

    def __init__(self, path, lag=0):
        self.cap = ClipCapture(path)
        self.fi = self.cap.offset - 1
        self.lag, self.frame = lag, None

    def at(self, n):
        n -= self.lag
        while self.fi < n:
            ok, f = self.cap.read()
            if not ok:
                break
            self.fi += 1
            self.frame = f
        return self.frame


def motion(path):
    cap, prev, out = cv2.VideoCapture(path), None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    return np.array(out)


def body_lag(face_clip, body_clip, max_lag=30):
    """Frames the body clip runs ahead of the face clip, from frame-difference motion."""
    a, b = motion(face_clip), motion(body_clip)
    n = min(len(a), len(b))
    a, b = (a[:n] - a[:n].mean()) / a[:n].std(), (b[:n] - b[:n].mean()) / b[:n].std()
    score = {k: float(np.mean(a[max(0, k):n + min(0, k)] * b[max(0, -k):n - max(0, k)]))
             for k in range(-max_lag, max_lag + 1)}
    return max(score, key=score.get)


# --------------------------------------------------------------------------- drawing
_bg: dict = {}


def background(shape):
    """The brand's low ground (cards and bands sit on it); footage tiles cover the rest."""
    if shape not in _bg:
        _bg[shape] = B.to_bgr(B.ground(SHAPES[shape], "low"))
    return _bg[shape].copy()


class Ops:
    """Text and the corner mark, drawn on the finished canvas in one Pillow pass. Any 9:16 text
    whose box leaves the safe zone is collected in Ops.outside and reported after the render."""
    outside: set = set()

    def __init__(self):
        self.items = []
        self.mark_y = None          # the credit's baseline: the mark sits on it

    def text(self, xy, s, f, fill=T.TEXT, anchor="la", bg=None, pad=8):
        self.items.append((xy, s, f, fill, anchor, bg, pad))

    def finish(self, can, shape):
        im = Image.fromarray(cv2.cvtColor(can, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        for xy, s, f, fill, anchor, bg, pad in self.items:
            b = d.textbbox(xy, s, font=f, anchor=anchor)
            if shape == "9x16" and (b[0] < SAFE[0] or b[1] < SAFE[1] or b[2] > SAFE[2] or b[3] > SAFE[3]):
                Ops.outside.add(s)
            if bg is not None:
                d.rectangle([b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad], fill=bg)
            d.text(xy, s, font=f, fill=fill, anchor=anchor)
        if shape == "9x16":
            B.mark(im, SAFE[2] - IN, SAFE[3] - IN)          # inside the safe zone's corner
        else:
            B.mark(im, im.width - 28, self.mark_y or im.height - 26)
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def wrap(s, f, maxw):
    words, lines = s.split(" "), [""]
    for w in words:
        t = (lines[-1] + " " + w).strip()
        if f.getlength(t) <= maxw or not lines[-1]:
            lines[-1] = t
        else:
            lines.append(w)
    return lines


def caption(ops, s, x, y, maxw, size, align="la", lead=1.22):
    """A caption block from (x, y) top; returns its bottom."""
    f = font("Bold", size)
    for k, line in enumerate(wrap(s, f, maxw)):
        ops.text((x, y + k * size * lead), line, f, T.TEXT, anchor=align)
    return y + len(wrap(s, f, maxw)) * size * lead


def credit(ops, x, y_bottom, maxw, size):
    ops.mark_y = y_bottom
    f = font("SemiBold", size)
    lines = [CREDIT] if f.getlength(CREDIT) <= maxw else CREDIT.split(" · ")
    lines = [w for line in lines for w in wrap(line, f, maxw)]
    for k, line in enumerate(reversed(lines)):
        ops.text((x, y_bottom - k * size * 1.35), line, f, T.TEXT_2, anchor="ls")


def tile_label(ops, x, y, s, size):
    ops.text((x, y), s, font("SemiBold", size), T.TEXT, anchor="la", bg=T.BG, pad=int(size * 0.4))


def put(can, tile, x, y):
    h, w = tile.shape[:2]
    can[y:y + h, x:x + w] = tile


def rect_for(boxes, aspect, fw, fh, pad=0.45, min_h=0.0, cy_bias=0.0, union=False):
    """A fixed crop (x0, y0, x1, y1) of the given aspect around the boxes' extents: robust
    (5th-95th percentile) by default; with union, every box of the clip plus a margin of pad
    times the union's height, and a warning if the shape cannot hold it."""
    b = np.array(boxes, float)
    if union:
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    else:
        x0, y0 = np.percentile(b[:, 0], 5), np.percentile(b[:, 1], 5)
        x1, y1 = np.percentile(b[:, 2], 95), np.percentile(b[:, 3], 95)
    h = max(y1 - y0, 1.0)
    bw, bh = x1 - x0 + 2 * pad * h, max(h * (1 + 2 * pad), min_h)
    r = rp.fit_aspect((x0 + x1) / 2, (y0 + y1) / 2 + cy_bias * h, bw, bh, aspect, fw, fh)
    if union and (r[0] > x0 + 1 or r[1] > y0 + 1 or r[2] < x1 - 1 or r[3] < y1 - 1):
        print(f"warning: a {aspect:.2f} crop cannot hold the boxes x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f}")
    return r


def face_boxes(rows):
    return [(num(r, "face_x"), num(r, "face_y"), num(r, "face_x") + num(r, "face_w"),
             num(r, "face_y") + num(r, "face_h")) for r in rows if r["face"] == "1"]


def phone_boxes(rows, cfg):
    return [(num(r, "phone_x"), num(r, "phone_y"), num(r, "phone_x") + num(r, "phone_w"),
             num(r, "phone_y") + num(r, "phone_h")) for r in rows
            if num(r, "phone_conf") is not None and num(r, "phone_conf") >= cfg.phone_conf]


def crop_to(frame, rect, size):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    return cv2.resize(frame[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA
                      if size[0] < x1 - x0 else cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- the app's overlay
class TileLook:
    """How a footage tile draws the app's scene (brand_v4.draw_driver): its stroke scale, the
    state as the frame's headline or as labels on the boxes, and the phone timer's run."""

    def __init__(self, s, headline=False, labels=True, clear=(), quiet=False):
        self.s, self.headline, self.labels, self.clear, self.quiet = s, headline, labels, clear, quiet
        self._phone_prev, self._phone_hold = 0.0, 0

    def draw(self, tile, sc):
        # the phone timer runs = its total grew on this frame (a phone in view), held 15 frames
        # over detector dropouts; a total left over from an earlier call is not running
        p = sc.get("phone_s", 0)
        self._phone_hold = 15 if p > self._phone_prev + 1e-6 else max(0, self._phone_hold - 1)
        self._phone_prev = p
        img = B.draw_driver(B.to_pil(tile), sc, self.s, labels=self.labels, headline=self.headline,
                            phone_counting=self._phone_hold > 0, clear=self.clear, quiet=self.quiet)
        return B.to_bgr(img)


def hud_tile(frame, r, st, cfg, rect, size, look):
    """Crop the frame to rect, scale to size, and draw the app's scene at that size."""
    x0, y0, x1, y1 = rect
    s = size[0] / (x1 - x0)
    tile = crop_to(frame, rect, size)
    sc = scene(r, st, cfg)
    mp = lambda p: ((p[0] - x0) * s, (p[1] - y0) * s)
    if sc["face"]:
        sc["face"] = (*mp(sc["face"][:2]), *mp(sc["face"][2:]))
    sc["eyes"] = [mp(p) for p in sc["eyes"]]
    if sc["phone"]:
        sc["phone"] = (*mp(sc["phone"][:2]), *mp(sc["phone"][2:]))
    return look.draw(tile, sc)


# --------------------------------------------------------------------------- render loop
class Enc:
    def __init__(self, path, w, h, fps):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.p = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", fps, "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print(f"{self.path}: {os.path.getsize(self.path) / 1e6:.1f} MB", flush=True)


def run(name, parts, shapes, stills=None):
    """parts: list of Part; each renders its frames into every shape's encoder in turn.
    With stills (seconds from the piece's start), write only those frames as PNGs."""
    total = sum(p.t1 - p.t0 for p in parts)
    if total > MAX_S:
        raise SystemExit(f"{name}: {total:.1f} s, over the {MAX_S:.0f} s limit for docs clips; split it")
    encs = {} if stills else {sh: Enc(os.path.join(OUT, f"{name}-{sh}.mp4"), *SHAPES[sh], "744/25")
                              for sh in shapes}
    t_piece = 0.0
    for part in parts:
        part.prepare(shapes)
        want = sorted(s - t_piece for s in stills or [] if 0 <= s - t_piece <= part.t1 - part.t0)
        for i in part.frames:
            if stills is not None:
                part.frame(i)                       # keep the readers in step
                if not want or part.rel(i) < want[0]:
                    continue
                tag = f"{t_piece + want.pop(0):05.1f}"
            for sh in shapes:
                ops = Ops()
                img = ops.finish(part.draw(sh, i, ops), sh)
                if stills is not None:
                    os.makedirs(os.path.join(OUT, "checks"), exist_ok=True)
                    cv2.imwrite(os.path.join(OUT, "checks", f"{name}-{sh}-{tag}.png"), img)
                else:
                    encs[sh].write(img)
        t_piece += part.t1 - part.t0
    for e in encs.values():
        e.close()
    if Ops.outside:
        print(f"{name}: 9:16 text outside the safe zone: {sorted(Ops.outside)}")
        Ops.outside.clear()


class Part:
    """A stretch [t0, t1] of one session, drawn by draw(shape, row index, ops)."""

    def __init__(self, stem, t0, t1, cams=("face",)):
        self.ses = Session.get(stem)
        self.cfg = self.ses.cfg
        self.t0, self.t1 = t0, t1
        self.frames = self.ses.idx(t0, t1)
        self.rows = [self.ses.rows[i] for i in self.frames]
        fa, fb = int(self.rows[0]["frame"]), int(self.rows[-1]["frame"])
        self.clips = {c: find_clip(stem, c, fa, fb) for c in cams}
        missing = [c for c, p in self.clips.items() if p is None]
        if missing:
            raise FileNotFoundError(f"{stem} {missing} clip for frames {fa}-{fb} not in media_src yet")
        self.readers = {}

    def open(self):
        lag = {}
        if "body" in self.clips:
            lag["body"] = body_lag(self.clips["face"], self.clips["body"])
            print(f"{self.ses.stem}: body camera runs {lag['body']} frames ahead; delayed to match")
        self.readers = {c: Reader(p, lag.get(c, 0)) for c, p in self.clips.items()}
        self.fw, self.fh = 1280, 720

    def prepare(self, shapes):
        self.open()

    def frame(self, i, cam="face"):
        return self.readers[cam].at(int(self.ses.rows[i]["frame"]))

    def rel(self, i):
        return self.ses.t[i] - self.t0


def timed(track, t):
    """track: [(t_from, text)] sorted; the last entry whose t_from <= t."""
    s = None
    for t_from, text in track:
        if t >= t_from:
            s = text
    return s


# --------------------------------------------------------------------------- V5 phone use
class PhonePart(Part):
    """Face and body camera, the app's face and phone boxes, the 10-in-30 s phone counter."""

    def __init__(self, stem, t0, t1, body_cx=660):
        super().__init__(stem, t0, t1, cams=("face", "body"))
        self.body_cx = body_cx
        c = self.cfg
        tp = next(self.ses.t[i] for i in self.frames
                  if (num(self.ses.rows[i], "phone_conf") or 0) >= c.phone_conf)
        self.alert_t = self.ses.event("phone", t0, t1)
        self.track = [(t0, "A driver takes a call"),
                      (tp + 0.2, "YOLOX finds the phone"),
                      (tp + 3.2, f"Alert at {c.phone_accum_s:.0f} s of phone in {c.phone_window_s:.0f} s"),
                      ]
        if self.alert_t:
            self.track.append((self.alert_t, f"{c.phone_accum_s:.0f} s reached: phone alert"))

    def prepare(self, shapes):
        self.open()
        boxes = face_boxes(self.rows) + phone_boxes(self.rows, self.cfg)
        self.L = {}
        for sh in shapes:
            W, H = SHAPES[sh]
            if sh == "4x3":
                tw, th = 860, 780
                L = dict(face=(G, G, tw, th), body=(2 * G + tw, G, W - 3 * G - tw, th), lab=24,
                         cap=(28, th + 2 * G + 14, 800, 44), card=(870, th + 2 * G + 10, W - 870 - 24, 176),
                         cred=(28, H - 24, 820, 20), u=1.0)
            elif sh == "4x5":
                th, bh = 594, 380
                L = dict(face=(G, G, W - 2 * G, th), body=(G, th + 2 * G, 520, bh), lab=22,
                         card=(520 + 2 * G, th + 2 * G, W - 520 - 3 * G, bh),
                         cap=(28, th + bh + 3 * G + 26, W - 56, 48), cred=(28, H - 30, 900, 22), u=1.15)
            else:
                th, bh = 800, 360
                L = dict(face=(0, 0, W, th), body=(0, th + G, 520, bh), lab=28,
                         cap=(TX, th + G + bh + 24, TW, 52),
                         card=(520 + 2 * G, th + G, SAFE[2] - 520 - 2 * G, bh),
                         cred=(TX, TB, 760, 22), u=1.25, lab_y=SAFE[1] + 12)
            fx, fy, fw_, fh_ = L["face"]
            L["face_r"] = rect_for(boxes, fw_ / fh_, self.fw, self.fh, pad=0.15, union=True)
            bx, by, bw, bh = L["body"]
            ch = 720 if sh == "4x3" else 600
            cw = ch * bw / bh
            x0 = float(np.clip(self.body_cx - cw / 2, 0, self.fw - cw))
            L["body_r"] = (x0, 720 - ch, x0 + cw, 720)
            L["hud"] = TileLook(STROKE[sh])
            L["face_lab"] = self.face_label_at(sh, L)
            self.L[sh] = L

    FACE_LABEL = "Face camera: the model's input"

    def face_label_at(self, sh, L):
        """Where the face tile's label goes: the tile's top-left (inside the 9:16 safe zone), or
        else its bottom-left, top-right or bottom-right, the first that keeps clear of every face
        box of the clip (a label never covers the box the model reads)."""
        fx, fy, fw_, fh_ = L["face"]
        x0, y0, x1, y1 = L["face_r"]
        k = fw_ / (x1 - x0)
        fb = np.array(face_boxes(self.rows), float)
        ux0, uy0 = fx + (fb[:, 0].min() - x0) * k, fy + (fb[:, 1].min() - y0) * k
        ux1, uy1 = fx + (fb[:, 2].max() - x0) * k, fy + (fb[:, 3].max() - y0) * k
        lab = L["lab"]
        f = font("SemiBold", lab)
        pad = int(lab * 0.4)
        l, t, r, b = f.getbbox(self.FACE_LABEL, anchor="la")
        w, h = r - l + 2 * pad, b - t + 2 * pad
        left = fx + max(18, SAFE[0] + 12 if sh == "9x16" else 18)
        right = fx + fw_ - max(18, fw_ - SAFE[2] + 12 if sh == "9x16" else 18) - (r - l)
        top, bottom = L.get("lab_y", fy + 14), fy + fh_ - 14 - b - pad
        cands = [(left, top), (left, bottom), (right, top), (right, bottom)]
        clear = lambda x, y: (x + r + pad < ux0 or x + l - pad > ux1 or      # noqa: E731
                              y + b + pad < uy0 or y + t - pad > uy1)
        return next(((x, y) for x, y in cands if clear(x, y)), cands[0])

    def draw(self, sh, i, ops):
        L, r, st, c = self.L[sh], self.ses.rows[i], self.ses.states[i], self.cfg
        can = background(sh)
        fx, fy, fw_, fh_ = L["face"]
        put(can, hud_tile(self.frame(i), r, st, c, L["face_r"], (fw_, fh_), L["hud"]), fx, fy)
        bx, by, bw, bh = L["body"]
        put(can, crop_to(self.frame(i, "body"), L["body_r"], (bw, bh)), bx, by)
        lab = L["lab"]
        tile_label(ops, *L["face_lab"], self.FACE_LABEL, lab)
        tile_label(ops, bx + (SAFE[0] + 12 if sh == "9x16" else 18), by + 14, "Body camera: for context", lab)
        x, y, w, size = L["cap"]
        caption(ops, timed(self.track, self.ses.t[i]), x, y, w, size)
        phone_card(can, ops, *L["card"], st, c, L["u"])
        credit(ops, *L["cred"])
        return can


def plate(can, x, y, w, h):
    """A card on the ground: an ink plate with a 1 px hairline."""
    cv2.rectangle(can, (x, y), (x + w, y + h), bgr(T.INK), -1)
    cv2.rectangle(can, (x, y), (x + w, y + h), bgr(T.LINE), 1)


def phone_card(can, ops, x, y, w, h, st, cfg, u=1.0):
    """The phone counter: its figure and word in amber while it runs ("Timer runs"), red once phone
    use fired ("Phone alert")."""
    fired = "phone" in st.alerts
    col = T.ALERT if fired else (T.WARN if st.phone_s > 0 else T.TEXT)
    plate(can, x, y, w, h)
    px = x + int(28 * u)
    f1, f2, f3 = font("SemiBold", 24 * u), font("ExtraBold", 54 * u), font("Bold", 30 * u)
    title = f"Phone in view, last {cfg.phone_window_s:.0f} s"
    tall = h > 260
    lines = ["Phone in view", f"in the last {cfg.phone_window_s:.0f} s"] if tall else [title]
    for k, line in enumerate(lines):
        ops.text((px, y + int(22 * u) + k * 24 * u * 1.3), line, f1, T.TEXT_2)
    val = f"{st.phone_s:.1f} s"
    vy = y + int(h * (0.5 if tall else 0.62))
    ops.text((px, vy), val, f2, col, anchor="ls")
    ops.text((px + f2.getlength(val) + 14 * u, vy), f"/ {cfg.phone_accum_s:.0f} s", f3, T.TEXT_2, anchor="ls")
    if st.phone_s > 0:              # the state's word in its colour: the timer running, then the alert
        fa = font("Bold", 30 * u)
        if tall:
            ops.text((px, vy + int(44 * u)), "Phone alert" if fired else "Timer runs", fa, col, anchor="la")
        else:
            ops.text((x + w - int(24 * u), vy), "Alert" if fired else "Timer runs", fa, col, anchor="rs")
    bx0, bx1 = px, x + w - int(28 * u)
    by0 = y + h - int(46 * u)
    by1 = by0 + int(20 * u)
    cv2.rectangle(can, (bx0, by0), (bx1, by1), bgr(T.LINE), -1)
    frac = min(1.0, st.phone_s / cfg.phone_accum_s)
    if frac > 0:
        cv2.rectangle(can, (bx0, by0), (bx0 + int((bx1 - bx0) * frac), by1), bgr(col), -1)


# --------------------------------------------------------------------------- V1 how it works
STEP_CAPTION = ["Two detectors: face_det_lite and YOLOX",
                "68 points; the arrow shows where the head points",
                "A 128 × 128 face crop gives eye and sunglasses scores",
                "Timers turn the signals into alerts"]
RP_FONTS = {"4x3": (30, 30, 24, 34), "4x5": (24, 24, 20, 28), "9x16": (36, 36, 30, 40)}


def use_rp(w, h, sh):
    """render_pipeline draws at module-level tile size and fonts: point them at this tile."""
    lab, n, sm, val = RP_FONTS[sh]
    rp.CW, rp.CH = w, h
    rp.F_LABEL, rp.F_NUM, rp.F_SMALL, rp.F_VAL = font("Bold", lab), font("ExtraBold", n), font("SemiBold", sm), font("Bold", val)


def panel3_fit(frame, r, cfg, w, h, u, frac=0.5):
    """render_pipeline.panel3 laid out for any tile: side by side when wide, stacked when not."""
    tile = np.full((h, w, 3), bgr(T.PANEL), np.uint8)
    wide = w / h >= 1.25
    top = int(86 * u)
    if wide:
        side = int(min(h - top - 60 * u, w * 0.46))
        ox, oy = int(24 * u), top + int(10 * u)
    else:
        side = int(min(w - 48 * u, (h - top) * frac))
        ox, oy = (w - side) // 2, top
    if r["face"] == "1":
        x, y, bw, bh = (int(round(num(r, k))) for k in ("face_x", "face_y", "face_w", "face_h"))
        crop = frame[max(0, y):y + bh, max(0, x):x + bw]
        if crop.size:
            inp = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
            tile[oy:oy + side, ox:ox + side] = cv2.resize(inp, (side, side), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(tile, (ox - 2, oy - 2), (ox + side + 1, oy + side + 1), bgr(T.LINE), 2)
    rp.text(tile, (ox, oy + side + int(10 * u)), "128 × 128 input", rp.F_SMALL, T.TEXT_2)
    if wide:
        bx = ox + side + int(40 * u)
        bw = w - bx - int(28 * u)
        y1 = oy + side // 2 - int(40 * u)
    else:
        bx, bw = int(24 * u), w - int(48 * u)
        y1 = oy + side + int(100 * u)
    rp.bar(tile, bx, y1, bw, "eyes closed", num(r, "eye_closed_p"), cfg.eye_closed_p)
    rp.bar(tile, bx, y1 + int((130 if wide else 96) * u), bw, "sunglasses", num(r, "sunglasses_p"), cfg.sunglasses_p)
    return tile


class PipelinePart(Part):
    """render_pipeline's four panels: 2x2 in 4:3 and 4:5, one step at a time in 9:16."""

    def __init__(self, stem, t0, t1, track, steps=(0, 1, 2, 3), step_at=None):
        super().__init__(stem, t0, t1)
        self.track = track
        self.steps = steps
        n = len(steps)
        self.step_at = step_at or [t0 + k * (t1 - t0) / n for k in range(n)]

    def prepare(self, shapes):
        self.open()
        self.L = {}
        for sh in shapes:
            W, H = SHAPES[sh]
            if sh == "4x3":
                band = 100
                tw, th = (W - 3 * G) // 2, (H - band - 3 * G) // 2
                L = dict(tiles=[(G + (k % 2) * (tw + G), G + (k // 2) * (th + G)) for k in range(4)],
                         cap=(28, H - band + 4, 1240, 34), cred=(28, H - 22, 1200, 18), u=0.75, tag=True)
            elif sh == "4x5":
                band = 236
                tw, th = (W - 3 * G) // 2, (H - band - 3 * G) // 2
                L = dict(tiles=[(G + (k % 2) * (tw + G), G + (k // 2) * (th + G)) for k in range(4)],
                         cap=(28, H - band + 22, W - 56, 46), cred=(28, H - 30, 900, 22), u=0.7, tag=False)
            else:
                tw, th = SAFE[2] - SAFE[0], 960
                L = dict(tiles=[(SAFE[0], SAFE[1])] * 4, cap=(TX, SAFE[1] + th + 30, TW, 46),
                         cred=(TX, TB, 760, 22), u=1.0, tag=True)
            L["size"] = (tw, th)
            use_rp(tw, th, sh)
            L["scene_r"], L["head_r"] = rp.framing(self.rows, self.fw, self.fh)
            L["hud_r"] = rect_for(face_boxes(self.rows) + phone_boxes(self.rows, self.cfg),
                                  tw / th, self.fw, self.fh, pad=3.0)
            L["hud"] = TileLook(STROKE[sh], headline=True,
                                clear=[(0, 0, tw, int(RP_FONTS[sh][0] * 2.4))])   # the step's plate
            self.L[sh] = L

    def tiles(self, sh, i, which):
        L, r, st, c = self.L[sh], self.ses.rows[i], self.ses.states[i], self.cfg
        tw, th = L["size"]
        use_rp(tw, th, sh)
        frame = self.frame(i)
        neutral = self.ses.neutral[i] or (num(r, "pitch_deg") or 0.0, num(r, "yaw_deg") or 0.0)
        out = []
        for k in which:
            if k == 0:
                tl = rp.panel1(frame, r, L["scene_r"], c)
            elif k == 1:
                tl = rp.panel2(frame, r, L["head_r"], neutral)
            elif k == 2:
                tl = panel3_fit(frame, r, c, tw, th, th / 680)
            else:
                tl = hud_tile(frame, r, st, c, L["hud_r"], (tw, th), L["hud"])
            rp.chip(tl, k)
            out.append(tl)
        return out

    def draw(self, sh, i, ops):
        L, t = self.L[sh], self.ses.t[i]
        can = background(sh)
        if sh == "9x16":
            k = self.steps[max(j for j, s in enumerate(self.step_at) if t >= s - 1e-6)]
            put(can, self.tiles(sh, i, [k])[0], *L["tiles"][0])
            x, y, w, size = L["cap"]
            bottom = caption(ops, STEP_CAPTION[k], x, y, w, size)
            # four squares: which step this is
            for j in range(4):
                sx = x + j * 40
                cv2.rectangle(can, (sx, int(bottom + 22)), (sx + 24, int(bottom + 46)),
                              bgr(T.ACCENT if j == k else T.LINE), -1)
        else:
            for k, tl in enumerate(self.tiles(sh, i, range(4))):
                put(can, tl, *L["tiles"][k])
            x, y, w, size = L["cap"]
            caption(ops, timed(self.track, t), x, y, w, size)
        credit(ops, *L["cred"])
        return can


# --------------------------------------------------------------------------- live strip
def row_spec(kind, cfg):
    """A strip row: label, value per (row, state, neutral), y range, limit lines, style."""
    rel = lambda k, j: (lambda r, st, n: None if num(r, k) is None or n is None else num(r, k) - n[j])
    return {
        "eye": dict(label="eye-closed score", get=lambda r, st, n: num(r, "eye_closed_p"), lo=0, hi=1,
                    lines=[(cfg.eye_closed_p, f"{cfg.eye_closed_p:.1f}")], style="line",
                    note=f"closed above {cfg.eye_closed_p:.1f}"),
        "sun": dict(label="sunglasses score", get=lambda r, st, n: num(r, "sunglasses_p"), lo=0, hi=1,
                    lines=[(cfg.sunglasses_p, f"{cfg.sunglasses_p:.1f}")], style="line",
                    note=f"sunglasses above {cfg.sunglasses_p:.1f}"),
        "closed": dict(label="eyes closed (s)", get=lambda r, st, n: st.closed_s, lo=0, hi=cfg.microsleep_s * 1.6,
                       lines=[(cfg.microsleep_s, f"microsleep {cfg.microsleep_s:.1f} s")], style="timer", limit=cfg.microsleep_s,
                       note=f"microsleep at {cfg.microsleep_s:.1f} s"),
        "away": dict(label="head away (s)", get=lambda r, st, n: st.away_s, lo=0, hi=cfg.long_distraction_s * 1.35,
                     lines=[(cfg.long_distraction_s, f"distraction {cfg.long_distraction_s:.1f} s")],
                     style="timer", limit=cfg.long_distraction_s,
                     note=f"distraction at {cfg.long_distraction_s:.1f} s"),
        "yaw": dict(label="head yaw (°)", get=rel("yaw_deg", 1), lo=-60, hi=60,
                    lines=[(cfg.yaw_cone_deg, f"+{cfg.yaw_cone_deg:.0f}°"), (-cfg.yaw_cone_deg, f"−{cfg.yaw_cone_deg:.0f}°")],
                    style="line", note=f"road within ±{cfg.yaw_cone_deg:.0f}°"),
        "pitch": dict(label="head pitch (°)", get=rel("pitch_deg", 0), lo=-40, hi=25,
                      lines=[(-cfg.eye_pitch_gate_deg, f"−{cfg.eye_pitch_gate_deg:.0f}°: eyes count above")],
                      style="line", note=f"eyes count above −{cfg.eye_pitch_gate_deg:.0f}°"),
    }[kind]


FACE_EYE_ALERTS = ("unresponsive", "sleep", "microsleep")      # the alerts the eyes-closed timer raises


def strip_state(kinds, st):
    """The period a strip frame is in, as the brand's (state, word): the alert the strip's timer
    raised (red, its banner word), the timer running (amber), the sunglasses notice (azure); None
    when all is calm. One period, one word."""
    if "closed" in kinds:
        a = next((a for a in FACE_EYE_ALERTS if a in st.alerts), None)
        if a:
            return ("alert", B.ALERT_NAME[a])
        if st.closed_s > 0:
            return ("warn", "Eyes closed")
    if "away" in kinds:
        if "distraction" in st.alerts:
            return ("alert", B.ALERT_NAME["distraction"])
        if st.away_s > 0:
            return ("warn", "Head away")
    if "sun" in kinds and not st.eyes_available:
        return ("info", "Eyes not visible")
    return None


class Strip:
    """Rows of per-frame values on one time axis, revealed up to the current frame. The app's
    state periods are bands behind the data over every row's full height (brand round 5): the
    state colour at BAND_ALPHA, a solid cap along the top, the state's word inside on an ink plate."""

    def __init__(self, part, kinds):
        ses, c = part.ses, part.cfg
        self.t0, self.t1 = part.t0, part.t1
        self.rows = []
        for k in kinds:
            sp = row_spec(k, c)
            v = [sp["get"](ses.rows[i], ses.states[i], ses.neutral[i]) for i in part.frames]
            sp["v"] = np.array([np.nan if x is None else x for x in v], float)
            self.rows.append(sp)
        self.t = ses.t[part.frames]
        st = [strip_state(kinds, ses.states[i]) for i in part.frames]
        self.runs = []                       # (k0, k1 exclusive, state, word)
        k = 0
        while k < len(st):
            if st[k] is None:
                k += 1
                continue
            j = k
            while j < len(st) and st[j] == st[k]:
                j += 1
            self.runs.append((k, j, *st[k]))
            k = j

    def state_at(self, k):
        return next(((s, w) for k0, k1, s, w in self.runs if k0 <= k < k1), None)

    def draw(self, can, ops, x, y, w, h, k_now, u=1.0):
        n = len(self.rows)
        gap = int(10 * u)
        rh = (h - gap * (n - 1)) // n
        X = lambda t: x + int((t - self.t0) / (self.t1 - self.t0) * w)
        fl, fs, fw = font("SemiBold", 22 * u), font("SemiBold", 19 * u), font("Bold", 24 * u)
        dt = float(np.median(np.diff(self.t))) if len(self.t) > 1 else 0.04
        end = lambda k1: self.t[k1] if k1 < len(self.t) else self.t[-1] + dt
        for j in range(n):
            plate(can, x, y + j * (rh + gap), w, rh)
        # the bands, behind everything else drawn on the rows
        shown = [(k0, min(k1, k_now + 1), s, wd, k1) for k0, k1, s, wd in self.runs if k0 <= k_now]
        for k0, k1, s, wd, _ in shown:
            x0, x1 = X(self.t[k0]), min(x + w, max(X(end(k1)), X(self.t[k0]) + 1))
            col, a = np.array(bgr(B.T.STATE[s]), float), B.T.BAND_ALPHA[s]
            for j in range(n):
                ry = y + j * (rh + gap)
                roi = can[ry + 1:ry + rh, x0:x1]
                roi[:] = (roi * (1 - a) + col * a).astype(np.uint8)
            cv2.rectangle(can, (x0, y), (x1 - 1, y + max(3, int(6 * u)) - 1), bgr(B.T.STATE[s]), -1)
        for (a0, a1, s1, _, _), (b0, _, s2, _, _) in zip(shown, shown[1:]):
            if a1 == b0 and s1 == s2:        # two periods of one colour that touch: an ink divider
                cv2.line(can, (X(self.t[b0]), y), (X(self.t[b0]), y + h), bgr(T.INK), max(2, int(2 * u)))
        for j, sp in enumerate(self.rows):
            ry = y + j * (rh + gap)
            top, bot = ry + int(min(46 * u, 0.42 * rh)), ry + rh - int(8 * u)
            Y = lambda v: int(bot - (np.clip(v, sp["lo"], sp["hi"]) - sp["lo"]) / (sp["hi"] - sp["lo"]) * (bot - top))
            for v, txt in sp["lines"]:
                yy = Y(v)
                for xx in range(x, x + w, int(14 * u)):
                    cv2.line(can, (xx, yy), (min(x + w, xx + int(7 * u)), yy), bgr(T.HAZE), max(1, int(2 * u)))
                ops.text((x + w - int(8 * u), yy - int(4 * u)), txt, fs, T.TEXT_2, anchor="rb")
            vs, ts = sp["v"][:k_now + 1], self.t[:k_now + 1]
            # a series line: copper for scores and angles, bone for timers (never a state colour)
            col = T.TEXT if sp["style"] == "timer" else T.ACCENT_LINE
            pts = [(X(tt), Y(vv)) for tt, vv in zip(ts, vs) if np.isfinite(vv)]
            if len(pts) > 1:
                cv2.polylines(can, [np.array(pts, np.int32)], False, bgr(col), max(2, int(3 * u)), cv2.LINE_AA)
            ops.text((x + int(12 * u), ry + int(8 * u)), sp["label"], fl, T.TEXT_2)
        # each band's word at the start of its own period, in its colour on an ink plate (brand
        # charts rule): a word wider than its band goes on two lines, then starts just past the
        # band's start and runs on over the calm stretch; one that would touch the row label or an
        # earlier word drops a row. Every distinct word appears on the strip; a repeat blink-length
        # period whose word is already shown, or a band whose start the same word already covers,
        # keeps the tint alone.
        pad, lab = int(6 * u), (x, y, x + int(12 * u + fl.getlength(self.rows[0]["label"]) + 12 * u), y + int(36 * u))
        lh, step = int(24 * u), int(30 * u)                     # a line's height, two lines' pitch
        placed, shown_words = [lab], {}                          # word: the plates it has on the strip
        for k0, _, s, wd, k1full in shown:
            x0, full = X(self.t[k0]), X(end(k1full)) - X(self.t[k0])
            lines = [wd]
            if fw.getlength(wd) + 2 * pad > full and " " in wd:
                cut = min(range(1, len(wd.split(" "))), key=lambda i: max(
                    fw.getlength(" ".join(wd.split(" ")[:i])), fw.getlength(" ".join(wd.split(" ")[i:]))))
                two = [" ".join(wd.split(" ")[:cut]), " ".join(wd.split(" ")[cut:])]
                if max(map(fw.getlength, two)) + 2 * pad <= full:
                    lines = two
            tw = max(map(fw.getlength, lines))
            inside = tw + 2 * pad <= full
            if not inside and s != "alert" and wd in shown_words:
                continue                     # a repeat blink-length period: its word is already on the strip
            if any(q[0] <= x0 <= q[2] + 4 * pad for q in shown_words.get(wd, ())):
                continue                     # the same word, placed just before, already runs over this band's start
            if not inside:
                lines, tw = [wd], fw.getlength(wd)                  # one line, starting just past the band's start
            bh = lh + step * (len(lines) - 1)
            box = None
            bx0 = min(x0 + pad + 2, x + w - int(tw) - pad - 4)      # a late period's word keeps inside the strip
            for row in range(8):
                by0 = y + int(6 * u) + pad + 3 + row * int(36 * u)
                b = (bx0 - pad, by0 - pad, bx0 + tw + pad, by0 + bh + pad)
                if b[3] > y + h:
                    break
                if not any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in placed):
                    box = b
                    break
            if box is None:
                continue
            placed.append(box)
            shown_words.setdefault(wd, []).append(box)
            for i, ln in enumerate(lines):
                ops.text((bx0, by0 + i * step), ln, fw, B.T.STATE[s], anchor="la", bg=T.INK, pad=pad)
        tn = self.t[k_now]
        cv2.line(can, (X(tn), y), (X(tn), y + h), bgr(T.TEXT), max(1, int(2 * u)))


class StripPart(Part):
    """The face camera with the app's overlay, an optional face_attrib_net panel, a live strip
    and a caption track."""

    def __init__(self, stem, t0, t1, strip, track, side=False, status=True):
        super().__init__(stem, t0, t1)
        self.kinds, self.track, self.side, self.status = strip, track, side, status

    def prepare(self, shapes):
        self.open()
        self.strip = Strip(self, self.kinds)
        boxes = face_boxes(self.rows)
        self.L = {}
        for sh in shapes:
            W, H = SHAPES[sh]
            if sh == "4x3":
                fh_ = 690
                if self.side:
                    L = dict(face=(G, G, 900, fh_), side=(924, 236, W - 924 - G, fh_ + G - 236),
                             cap=(940, 28, W - 940 - 24, 40))
                else:
                    L = dict(face=(G, G, 940, fh_), cap=(976, 36, W - 976 - 28, 44),
                             cards=(964, 236, W - 964 - G, 150))
                L.update(strip=(G, fh_ + 2 * G, W - 2 * G, 1000 - fh_ - 2 * G), cred=(28, H - 26, 1200, 20),
                         u=1.0, su=1.0)
            elif sh == "4x5":
                fh_ = 700
                L = dict(face=(G, G, 640 if self.side else W - 2 * G, fh_), cap=(28, fh_ + 2 * G + 16, W - 56, 46),
                         strip=(G, fh_ + 150, W - 2 * G, 1250 - fh_ - 150), cred=(28, H - 30, 900, 22),
                         u=0.95, su=1.0)
                if self.side:
                    L["side"] = (640 + 2 * G, G, W - 640 - 3 * G, fh_)
            else:
                fh_ = 640 if self.side else 820
                y = fh_ + G
                L = dict(face=(0, 0, W, fh_), u=1.15, su=1.2)
                if self.side:
                    L["side"] = (SAFE[0], y, SAFE[2] - SAFE[0], 360)
                    y += 360 + G
                L["cap"] = (TX, y + 14, TW, 48)
                L["strip"] = (SAFE[0], y + 150, SAFE[2] - SAFE[0], SAFE[3] - 80 - (y + 150))
                L["cred"] = (TX, TB, 760, 22)
            fx, fy, fw_, fh2 = L["face"]
            L["face_r"] = rect_for(boxes, fw_ / fh2, self.fw, self.fh, pad=1.2 if sh != "9x16" else 1.6)
            L["hud"] = TileLook(STROKE[sh], headline=self.status and sh != "9x16",
                                clear=[(0, 0, fw_, SAFE[1])] if sh == "9x16" else ())
            self.L[sh] = L

    def draw(self, sh, i, ops):
        L, r, st, c = self.L[sh], self.ses.rows[i], self.ses.states[i], self.cfg
        can = background(sh)
        frame = self.frame(i)
        fx, fy, fw_, fh_ = L["face"]
        tile = hud_tile(frame, r, st, c, L["face_r"], (fw_, fh_), L["hud"])
        put(can, tile, fx, fy)
        if "side" in L:
            sx, sy, sw, sh_ = L["side"]
            use_rp(sw, sh_, "4x5" if sh != "9x16" else "4x3")
            tl = panel3_fit(frame, r, c, sw, sh_, sh_ / 680 if sw / sh_ < 1.25 else 0.8)
            rp.chip(tl, 2)
            put(can, tl, sx, sy)
        x, y, w, size = L["cap"]
        caption(ops, timed(self.track, self.ses.t[i]), x, y, w, size)
        k = self.frames.index(i)
        self.strip.draw(can, ops, *L["strip"], k, L["su"])
        if "cards" in L:
            x, y, w, h = L["cards"]
            state = self.strip.state_at(k)
            for j, sp in enumerate(self.strip.rows):
                readout(can, ops, x, y + j * (h + G), w, h, sp, sp["v"][k], state)
        credit(ops, *L["cred"])
        return can


def readout(can, ops, x, y, w, h, sp, v, state=None):
    """One strip row's current value, big: timers in their state colour, scores in bone. A timer
    whose state is up names it at the top right, in its colour (the strip's band word)."""
    timer = sp["style"] == "timer"
    if timer:                       # amber figures while the timer runs, red past its limit
        col = T.TEXT if not v else (T.ALERT if v >= sp["limit"] else T.WARN)
    else:
        col = T.TEXT
    plate(can, x, y, w, h)
    ops.text((x + 28, y + 18), sp["label"], font("SemiBold", 24), T.TEXT_2)
    unit = sp["label"].split("(")[-1].rstrip(")") if "(" in sp["label"] else ""
    if not np.isfinite(v):
        txt = "no face"
    elif unit == "s":
        txt = f"{v:.1f} s"
    elif unit == "°":
        txt = f"{v:+.0f}°".replace("-", "−")
    else:
        txt = f"{v:.2f}"
    ops.text((x + 28, y + h - 26), txt, font("ExtraBold", 56), col, anchor="ls")
    ops.text((x + w - 20, y + h - 28), sp["note"], font("SemiBold", 20), T.TEXT_2, anchor="rs")
    if timer and state and state[0] in ("warn", "alert") and v:
        ops.text((x + w - 20, y + 18), state[1], font("Bold", 24), B.T.STATE[state[0]], anchor="ra")


class ModelPart(Part):
    """What the models see, close up: the landmarks and pose (panel 2) and face_attrib_net's
    128 x 128 crop with its scores (panel 3)."""

    def __init__(self, stem, t0, t1, track):
        super().__init__(stem, t0, t1)
        self.track = track

    def prepare(self, shapes):
        self.open()
        self.L = {}
        for sh in shapes:
            W, H = SHAPES[sh]
            if sh == "4x3":
                tw, th = (W - 3 * G) // 2, H - G - 150
                L = dict(t=[(G, G, tw, th), (2 * G + tw, G, tw, th)], cap=(28, th + G + 30, 1300, 42),
                         cred=(28, H - 26, 1200, 20), rp="4x3")
            elif sh == "4x5":
                tw = W - 2 * G
                L = dict(t=[(G, G, tw, 560), (G, 2 * G + 560, tw, 480)], cap=(28, 3 * G + 1040 + 24, W - 56, 46),
                         cred=(28, H - 30, 900, 22), rp="4x3")
            else:
                tw = SAFE[2] - SAFE[0]
                L = dict(t=[(SAFE[0], SAFE[1], tw, 600), (SAFE[0], SAFE[1] + 600 + G, tw, 440)],
                         cap=(TX, SAFE[1] + 1040 + G + 18, TW, 46), cred=(TX, TB, 760, 22), rp="4x3")
            x, y, w, h = L["t"][0]
            use_rp(w, h, L["rp"])
            L["head_r"] = rp.framing(self.rows, self.fw, self.fh)[1]
            self.L[sh] = L

    def draw(self, sh, i, ops):
        L, r, c = self.L[sh], self.ses.rows[i], self.cfg
        can = background(sh)
        frame = self.frame(i)
        neutral = self.ses.neutral[i] or (num(r, "pitch_deg") or 0.0, num(r, "yaw_deg") or 0.0)
        (x, y, w, h), (x2, y2, w2, h2) = L["t"]
        use_rp(w, h, L["rp"])
        tl = rp.panel2(frame, r, L["head_r"], neutral)
        rp.chip(tl, 1)
        put(can, tl, x, y)
        use_rp(w2, h2, L["rp"])
        tl = panel3_fit(frame, r, c, w2, h2, min(w2, h2) / 600, frac=0.62)
        rp.chip(tl, 2)
        put(can, tl, x2, y2)
        cx, cy, cw, size = L["cap"]
        caption(ops, timed(self.track, self.ses.t[i]), cx, cy, cw, size)
        credit(ops, *L["cred"])
        return can


class MontagePart:
    """Several drivers at once, each tile the app's face box, eye points, phone box and banner."""

    def __init__(self, picks, caption_text="The same app on different drivers"):
        self.subs = [Part(stem, t0, t1) for stem, t0, t1, _ in picks]
        self.labels = [lab for *_, lab in picks]
        self.cap_text = caption_text
        n = min(len(p.frames) for p in self.subs)
        self.frames = list(range(n))
        self.t0, self.t1 = 0.0, n * 25 / 744

    def rel(self, i):
        return i * 25 / 744

    def frame(self, i):
        return [p.frame(p.frames[i]) for p in self.subs]

    def prepare(self, shapes):
        for p in self.subs:
            p.open()
        self.L = {}
        for sh in shapes:
            W, H = SHAPES[sh]
            card = None
            if sh == "4x3" and len(self.subs) < 9:
                # 8 drivers: the ninth cell (bottom right) is the caption card, with the credit
                # and the corner mark that sits in the frame's corner
                cols, rows = 3, 3
                tw, th = (W - (cols + 1) * G) // cols, (H - (rows + 1) * G) // rows
                x0, y0 = G, G
                card = (x0 + 2 * (tw + G), y0 + 2 * (th + G), tw, th)
                cap, cred = (card[0] + 24, card[1] + 28, tw - 48, 38), (card[0] + 24, H - 28, tw - 110, 17)
            elif sh == "4x3":
                cols, rows, band = 3, 3, 96
                tw, th = (W - (cols + 1) * G) // cols, (H - band - (rows + 1) * G) // rows
                x0, y0, cap, cred = G, G, (28, H - band + 4, 1240, 36), (28, H - 22, 1200, 18)
            elif sh == "4x5":
                cols, rows, band = 2, 3, 230
                tw, th = (W - (cols + 1) * G) // cols, (H - band - (rows + 1) * G) // rows
                x0, y0, cap, cred = G, G, (28, H - band + 24, W - 56, 46), (28, H - 30, 900, 22)
            else:
                cols, rows = 2, 4
                tw, th = (W - G) // 2, 240
                x0, y0 = 0, SAFE[1]
                cap, cred = (TX, y0 + rows * (th + G) + 14, TW, 48), (TX, TB, 760, 22)
            tiles = [(x0 + (k % cols) * (tw + G), y0 + (k // cols) * (th + G)) for k in range(cols * rows)]
            tiles = tiles[:min(len(self.subs), cols * rows - (card is not None))]
            rects = [rect_for(face_boxes(p.rows) + phone_boxes(p.rows, p.cfg), tw / th, p.fw, p.fh, pad=0.7)
                     for p in self.subs[:len(tiles)]]
            lab = 22 if sh != "9x16" else 24
            huds = [TileLook(STROKE[sh], quiet=True, clear=[self.label_rect(sh, x, y, k, lab)])   # no headline under the tile's label
                    for k, (x, y) in enumerate(tiles)]
            self.L[sh] = dict(tiles=tiles, size=(tw, th), rects=rects, huds=huds, cap=cap, cred=cred, card=card,
                              lab=lab)

    @staticmethod
    def label_x(sh, x):
        return max(x + 12, SAFE[0] + 12) if sh == "9x16" else x + 12

    def label_rect(self, sh, x, y, k, lab):
        """The tile label's plate (x, y, w, h) in the tile's px, grown by a few px."""
        pad = int(lab * 0.4) + 6
        l, t, r, b = font("SemiBold", lab).getbbox(self.labels[k], anchor="la")
        return (self.label_x(sh, x) - x + l - pad, 12 + t - pad, r - l + 2 * pad, b - t + 2 * pad)

    def draw(self, sh, i, ops):
        L = self.L[sh]
        can = background(sh)
        frames = self.frame(i)
        if L["card"]:
            x, y, w, h = L["card"]
            plate(can, x, y, w, h)
        for k, (x, y) in enumerate(L["tiles"]):
            p = self.subs[k]
            j = p.frames[i]
            put(can, hud_tile(frames[k], p.ses.rows[j], p.ses.states[j], p.cfg, L["rects"][k], L["size"],
                              L["huds"][k]), x, y)
            tile_label(ops, self.label_x(sh, x), y + 12, self.labels[k], L["lab"])
        cx, cy, cw, size = L["cap"]
        caption(ops, self.cap_text, cx, cy, cw, size)
        credit(ops, *L["cred"])
        return can


# --------------------------------------------------------------------------- picking moments
def moments(kind):
    return [m for m in csv.DictReader(open(f"{DMD}/moments.csv")) if m["kind"] == kind]


def yaw_jitter(ses, idx):
    y = [num(ses.rows[i], "yaw_deg") for i in idx if ses.rows[i]["face"] == "1"]
    y = np.array([v for v in y if v is not None])
    return float(np.mean(np.abs(np.diff(y)))) if len(y) > 2 else 99.0


def pick_phone(cams, pre=12.4, post=3.6):
    """Phone calls whose alert fired (tuned), with clips cut, no other alert in the window and
    the counter starting near zero; steadiest head pose first. -> [(stem, t0, t1, jitter)]"""
    out = []
    for m in moments("phone"):
        if m["tuned"] != "True" or not m["latency"]:
            continue
        stem, ta = m["session"], float(m["t0"]) + float(m["latency"])
        if not glob.glob(f"{SRC}/{stem}_f*_face.mp4"):
            continue
        ses = Session.get(stem)
        ta = ses.event("phone", ta - 0.5, ta + 0.5) or ta
        t0, t1 = ta - pre, ta + post
        idx = ses.idx(t0, t1)
        fa, fb = int(ses.rows[idx[0]]["frame"]), int(ses.rows[idx[-1]]["frame"])
        if any(find_clip(stem, c, fa, fb) is None for c in cams):
            continue
        if any(t0 <= e.t <= t1 and e.kind != "phone" for e in ses.events) or ses.states[idx[0]].phone_s > 1.0:
            continue
        out.append((stem, round(t0, 2), round(t1, 2), yaw_jitter(ses, idx)))
    if not out:
        raise FileNotFoundError(f"no clean phone moment with {cams} clips yet")
    return sorted(out, key=lambda x: x[3])


def driver(stem):
    return "_".join(stem.split("_")[:2])


def window_ok(ses, t0, t1, cams=("face",)):
    idx = ses.idx(t0, t1)
    if len(idx) < 10:
        return None
    fa, fb = int(ses.rows[idx[0]]["frame"]), int(ses.rows[idx[-1]]["frame"])
    return idx if all(find_clip(ses.stem, c, fa, fb) for c in cams) else None


def pick_closure(fired, pre=4.0, post=2.5, nod=False):
    """Labelled eye closures of 1.5 s or more. fired: microsleep fired (tuned) and no other alert
    in the window, earliest alert first. nod: missed, with the head pitched below the eye gate.
    -> [(stem, t0, t1, t_closure, t_alert, pitch)]"""
    out = []
    for m in moments("closure"):
        if m["tuned"] != str(fired) or not glob.glob(f"{SRC}/{m['session']}_f*_face.mp4"):
            continue
        ses = Session.get(m["session"])
        tc, d = float(m["t0"]), float(m["dur"])
        ta = ses.event("microsleep", tc, tc + d + 0.5) if fired else None
        if fired and ta is None:
            continue
        t0, t1 = tc - pre, (ta if fired else tc + d) + post
        idx = window_ok(ses, t0, t1)
        if not idx:
            continue
        other = [e for e in ses.events if t0 <= e.t <= t1 and e.kind not in ("microsleep", "sleep")]
        ci = [i for i in idx if tc <= ses.t[i] <= tc + d and ses.neutral[i] and num(ses.rows[i], "pitch_deg") is not None]
        pitch = float(np.median([num(ses.rows[i], "pitch_deg") - ses.neutral[i][0] for i in ci])) if ci else 0.0
        if nod and pitch > -ses.cfg.eye_pitch_gate_deg:
            continue
        if fired and other:
            continue
        out.append((ses.stem, round(t0, 2), round(t1, 2), tc, ta, pitch, len(other)))
    if not out:
        raise FileNotFoundError(f"no {'fired' if fired else 'missed'} closure{' with a nod' if nod else ''} clip yet")
    key = (lambda x: (x[6], x[4] - x[3])) if fired else (lambda x: (x[6], x[5]))
    out.sort(key=key)
    # one per driver first, so pieces that take the second pick show another person
    seen, first, rest = set(), [], []
    for o in out:
        (rest if driver(o[0]) in seen else first).append(o)
        seen.add(driver(o[0]))
    return first + rest


def pick_glasses(pre=4.0, post=2.5):
    """eyes_unavailable notices (tuned) on a frontal face whose eyeglasses score is high: clear
    glasses read as sunglasses. -> [(stem, t0, t1, t_notice, median sunglasses score)]"""
    out = []
    stems = sorted({os.path.basename(p).split("_f")[0] for p in glob.glob(f"{SRC}/*_face.mp4")})
    for stem in stems:
        if not os.path.exists(f"{DMD}/frames/{stem}_frames.csv"):
            continue
        ses = Session.get(stem)
        for te in [e.t for e in ses.events if e.kind == "eyes_unavailable"]:
            t0, t1 = te - pre, te + post
            idx = window_ok(ses, t0, t1)
            if not idx:
                continue
            f = [i for i in idx if ses.rows[i]["face"] == "1"]
            if len(f) < 0.9 * len(idx):
                continue
            yaw = np.median([abs(num(ses.rows[i], "yaw_deg") or 99) for i in f])
            gl = float(np.median([num(ses.rows[i], "glasses_p") or 0 for i in f]))
            sun = float(np.median([num(ses.rows[i], "sunglasses_p") or 0 for i in f if ses.t[i] <= te]))
            off = 0.0                                   # how long the eye signals then stay off
            for i in ses.idx(te, te + 10):
                if ses.states[i].eyes_available:
                    break
                off = ses.t[i] - te
            t1 = te + max(1.2, min(off, post))
            other = [e for e in ses.events if t0 <= e.t <= t1 and e.kind != "eyes_unavailable"] + \
                [i for i in ses.idx(t0, t1) if ses.states[i].phone_s > 0
                 or set(ses.states[i].alerts) - {"eyes_unavailable"}]    # nothing else going on
            if yaw <= ses.cfg.eye_abs_yaw_deg and gl > 0.5 and off >= 0.5 and not other \
                    and window_ok(ses, t0, t1):
                out.append((stem, round(t0, 2), round(t1, 2), te, sun))
    if not out:
        raise FileNotFoundError("no glasses clip yet")
    return sorted(out, key=lambda x: -x[4])         # clearest sunglasses reading first


def pick_montage(n=9, dur=8.0):
    """One moment per driver: a phone call whose alert fired, else a stretch of normal driving.
    -> [(stem, t0, t1, label)]"""
    cands = []
    for kind, label, ev in (("phone", "Phone call", "phone"), ("normal", "Normal driving", None)):
        for m in moments(kind):
            if (ev and m["tuned"] != "True") or not glob.glob(f"{SRC}/{m['session']}_f*_face.mp4"):
                continue
            ses = Session.get(m["session"])
            if ev:
                ta = ses.event(ev, float(m["t0"]) - 0.5, float(m["t0"]) + float(m["dur"]) + 16)
                if ta is None:
                    continue
                t0 = ta - dur + 2.0
            else:
                t0 = float(m["t0"])
            if window_ok(ses, t0, t0 + dur):
                cands.append((ses.stem, round(t0, 2), round(t0 + dur, 2), label))
    best = {}                                         # driver -> label -> first moment
    for c in cands:
        best.setdefault(driver(c[0]), {}).setdefault(c[3], c)
    pick = []
    for k, d in enumerate(sorted(best)[:n]):          # one tile per driver, phone and normal in turn
        want = "Phone call" if k % 2 == 0 else "Normal driving"
        pick.append(best[d].get(want) or next(iter(best[d].values())))
    if len(pick) < n - 1:                             # 8 drivers: the 4:3 grid takes a caption cell
        raise FileNotFoundError(f"montage: {len(pick)} drivers with clips, {n - 1} or more wanted")
    return pick


# --------------------------------------------------------------------------- pieces
def nth_driver(cands, k):
    """The first candidate of the k-th distinct driver (V4, V1 and V2 each show another person);
    the last driver there is when there are fewer."""
    firsts = []
    for c in cands:
        if driver(c[0]) not in [driver(f[0]) for f in firsts]:
            firsts.append(c)
    return firsts[min(k, len(firsts) - 1)]


def closure_pick(k, pre, post):
    """Fired closure k for V4 (0), V1 (1) and V2 (2), ranked once on the widest window so the
    three pieces show three different drivers whatever their own margins.
    -> (stem, t0, t1, t_closure, t_alert)"""
    c = nth_driver(pick_closure(True, pre=5.0, post=2.5), k)
    stem, tc, ta = c[0], c[3], c[4]
    return stem, round(tc - pre, 2), round(ta + post, 2), tc, ta


def v5():
    v1_driver = driver(pick_phone(("face",), pre=12.0, post=3.0)[0][0])
    cands = pick_phone(("face", "body"))
    stem, t0, t1, j = next((c for c in cands if driver(c[0]) != v1_driver), cands[0])   # not v1's driver
    print(f"v5: {stem} {t0}-{t1} s (yaw jitter {j:.1f} deg/frame)")
    return [PhonePart(stem, t0, t1, body_cx=640)]


def v1():
    stem, t0, t1, j = pick_phone(("face",), pre=12.0, post=3.0)[0]
    print(f"v1: {stem} {t0}-{t1} s (yaw jitter {j:.1f} deg/frame)")
    ses = Session.get(stem)
    ta = ses.event("phone", t0, t1)
    c = ses.cfg
    track = [(t0, "Every frame goes through four steps"),
             (t0 + 4.0, "Phone at the ear: the phone timer counts"),
             (ta, f"Phone in view {c.phone_accum_s:.0f} s: alert")]
    parts = [PipelinePart(stem, t0, t1, track, step_at=[t0, t0 + 3.5, t0 + 7.0, ta - 2.0])]
    try:
        cl = closure_pick(2, pre=5.0, post=2.0)   # V4 the first driver, V2 the fourth; the second yawns
    except FileNotFoundError as e:
        print(f"v1: phone part only ({e})")
        return parts
    stem, t0, t1, tc, ta = cl[:5]
    print(f"v1: microsleep {stem} {t0}-{t1} s")
    track = [(t0, "Eyes closing: face_attrib_net's score rises"),
             (ta, f"Eyes closed {c.microsleep_s:.1f} s: microsleep alert")]
    parts.append(PipelinePart(stem, t0, t1, track, steps=(2, 3), step_at=[t0, ta - 1.5]))
    return parts


def v4():
    stem, t0, t1, tc, ta = closure_pick(0, pre=4.0, post=2.5)
    print(f"v4: {stem} {t0}-{t1} s, closure {tc}, alert {ta}")
    c = Session.get(stem).cfg
    track = [(t0, "face_attrib_net scores the eyes on every frame"),
             (tc, "Eyes closed: the timer starts"),
             (ta, f"Closed {c.microsleep_s:.1f} s: microsleep alert")]
    return [StripPart(stem, t0, t1, ["eye", "closed"], track)]


def v2():
    stem, t0, t1, tc, ta = closure_pick(3, pre=3.5, post=2.0)
    print(f"v2: {stem} {t0}-{t1} s, closure {tc}")
    c = Session.get(stem).cfg
    track = [(t0, "face_attrib_net gets a 128 × 128 crop of the face"),
             (tc, f"Eyes closed: score above {c.eye_closed_p:.1f}")]
    return [ModelPart(stem, t0, t1, track)]


def v6():
    parts = []
    stem, t0, t1, te, _ = pick_glasses()[0]
    c = Session.get(stem).cfg
    print(f"v6 glasses: {stem} {t0}-{t1} s, eyes off at {te}")
    parts.append(StripPart(stem, t0, t1, ["sun"], [
        (t0, "Clear glasses"),
        (t0 + 1.5, "face_attrib_net scores them as sunglasses"),
        (te, f"After {c.sunglasses_on_s:.0f} s the eye signals switch off")], side=True))
    # DMD labels this parked session looking_road while her head turns a median 29-58° away (all 22 of its
    # "false" distraction alerts checked on frames: media/dmd/checks/ge28-false-distraction-review.png)
    stem, t0, t1 = "gE_28_s2_0315T1012", 12.6, 21.6
    ses = Session.get(stem)
    idx = ses.idx(t0, t1)
    dev = max(abs(num(ses.rows[i], "yaw_deg") - ses.neutral[i][1]) for i in idx
              if ses.rows[i]["face"] == "1" and ses.neutral[i] and num(ses.rows[i], "yaw_deg") is not None)
    te = ses.event("distraction", t0, t1)
    print(f"v6 head pose: {stem} {t0}-{t1} s, max yaw {dev:.1f}, alert {te}")
    parts.append(StripPart(stem, t0, t1, ["yaw", "away"], [
        (t0, "DMD's label: eyes on the road"),
        (t0 + 1.2, f"Her head turns up to {dev:.0f}° away"),
        (te, "Alert. The label calls it false")]))
    try:
        n = pick_closure(False, pre=2.5, post=2.0, nod=True)[0]
    except FileNotFoundError as e:
        print(f"v6: without the nodding-head part for now ({e})")
        return parts
    stem, t0, t1, tc = n[:4]
    c = Session.get(stem).cfg
    print(f"v6 nod: {stem} {t0}-{t1} s, closure {tc}, pitch {n[5]:.0f}")
    parts.append(StripPart(stem, t0, t1, ["eye", "pitch", "closed"], [
        (t0, "Eyes closed, head nodding down"),
        (tc + 0.6, f"Below −{c.eye_pitch_gate_deg:.0f}° pitch, closed eyes don't count"),
        (tc + 2.2, "No microsleep alert: a miss")]))
    return parts


def v3():
    return [MontagePart(pick_montage())]


PIECES = {"v5-phone": v5, "v1-how": v1, "v4-drowsy": v4, "v2-model": v2, "v3-drivers": v3, "v6-failures": v6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pieces", nargs="*", help="piece names or prefixes (v1, v5), or all")
    ap.add_argument("--shapes", default="4x3,4x5,9x16")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--still", type=float, nargs="*", help="only write PNGs at these seconds")
    a = ap.parse_args()
    shapes = a.shapes.split(",")
    names = list(PIECES) if "all" in a.pieces else [n for n in PIECES if any(n.startswith(p) for p in a.pieces)]
    if a.list or not names:
        for n, fn in PIECES.items():
            try:
                fn()
                print(f"{n}: ready")
            except (FileNotFoundError, StopIteration) as e:
                print(f"{n}: waiting ({e})")
        return
    for n in names:
        try:
            parts = PIECES[n]()
        except FileNotFoundError as e:
            print(f"{n}: skipped, {e}")
            continue
        run(n, parts, shapes, a.still)


if __name__ == "__main__":
    main()
