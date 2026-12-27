"""Render the pipeline as one 4:3 clip of four numbered panels, for the README hero.

Everything drawn comes from the board: the per-frame CSV that `dms_frames.py` or
`dms_app.py` wrote (face box, 68 landmarks, head pose, face_attrib_net scores, YOLOX phone
box), replayed through `DriverMonitor` for the decision. The Mac only draws.

  1  Find the face and the phone   face_det_lite box and YOLOX "cell phone" box
  2  Landmarks and head pose       facemap_3dmm's 68 points and a nose arrow from the pose
  3  What face_attrib_net sees     the 128 x 128 face crop it gets, and its eye-closed and
                                   sunglasses scores against the 0.5 line
  4  The decision                  the app's own overlay (hud.py), timers and alert banner

Framing is fixed per clip (computed from every face box), so only the model outputs move.

    .venv/bin/python scripts/render_pipeline.py results/eval/day_events_1_frames.csv \
        ~/Datasets/driver-monitoring/takes/day_events_1.mp4 --start 20 --end 32 \
        -o results/visuals/hero-pipeline.mp4
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_tokens as T
import brand_v4 as B
from driver_state import DriverMonitor
from clipcap import ClipCapture
from brandmark import BugShade, mark_bgr, mark_file
from hud import Hud, blend, clock_text
from replay import parse_overrides, signals
from scene import scene

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "assets", "fonts")
W, H, G = 1440, 1080, 12
CW, CH = (W - 3 * G) // 2, (H - 3 * G) // 2
LABELS = ["Find the face and the phone", "Landmarks and head pose",
          "What face_attrib_net sees", "The decision"]


def bgr(c):
    return c[2], c[1], c[0]


def font(w, s):
    return ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{w}.ttf"), s)


F_LABEL, F_NUM, F_SMALL, F_VAL = font("Bold", 30), font("ExtraBold", 30), font("SemiBold", 24), font("Bold", 34)


def num(r, k):
    v = r.get(k)
    return float(v) if v not in ("", None) else None


def fit_aspect(cx, cy, bw, bh, aspect, fw, fh):
    if bw / bh < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    if bh > fh:
        bh, bw = fh, fh * aspect
    if bw > fw:
        bw, bh = fw, fw / aspect
    x0 = float(np.clip(cx - bw / 2, 0, fw - bw))
    y0 = float(np.clip(cy - bh / 2, 0, fh - bh))
    return x0, y0, x0 + bw, y0 + bh


def view(frame, rect, size):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    tile = cv2.resize(frame[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)
    return tile, (lambda p: (int(round((p[0] - x0) * sx)), int(round((p[1] - y0) * sy)))), sx


def outlined_rect(img, p0, p1, colour, t):
    cv2.rectangle(img, p0, p1, bgr(T.BG), t + 4, cv2.LINE_AA)
    cv2.rectangle(img, p0, p1, bgr(colour), t, cv2.LINE_AA)


def dot(img, p, r, colour):
    cv2.circle(img, p, r + 1, bgr(T.BG), -1, cv2.LINE_AA)
    cv2.circle(img, p, r, bgr(colour), -1, cv2.LINE_AA)


def text(img, xy, s, f, fill, anchor="la", bg=None, pad=8):
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    if bg is not None:
        b = d.textbbox(xy, s, font=f, anchor=anchor)
        d.rectangle([b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad], fill=bg)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)
    img[:] = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def chip(img, k):
    """The step's number in copper and its name in bone, on one ink plate (copper is never a fill)."""
    w = F_NUM.getlength(f"{k + 1}")
    text(img, (18, 18), f"{k + 1}" + " " * 2 + LABELS[k], F_LABEL, T.BG, bg=T.BG, pad=10)
    text(img, (18, 18), f"{k + 1}", F_NUM, T.ACCENT)
    text(img, (18 + w + F_LABEL.getlength("  "), 18), LABELS[k], F_LABEL, T.TEXT)


def framing(rows, fw, fh):
    boxes = np.array([[num(r, k) for k in ("face_x", "face_y", "face_w", "face_h")]
                      for r in rows if r["face"] == "1"])
    med = np.median(boxes, axis=0)
    cx, cy = med[0] + med[2] / 2, med[1] + med[3] / 2
    scene_r = fit_aspect(cx, cy + 0.25 * med[3], 4.2 * med[3] * CW / CH, 4.2 * med[3], CW / CH, fw, fh)
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = (boxes[:, 0] + boxes[:, 2]).max(), (boxes[:, 1] + boxes[:, 3]).max()
    pad = 0.2 * (y1 - y0)
    head_r = fit_aspect((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, CW / CH, fw, fh)
    return scene_r, head_r


STROKE = 0.9        # fine.Overlay's stroke scale for the panels (the brand's sizes per 1600 px)


def panel1(frame, r, rect, cfg):
    """The two detectors' boxes (fine.Overlay): the face in azure, the phone in pink (a second
    class), each with its plate."""
    tile, at, s = view(frame, rect, (CW, CH))
    o = B.F.Overlay(B.to_pil(tile), s=STROKE)
    off = B.F.BOX / 2 * o.s
    if r["face"] == "1":
        x, y, w, h = (num(r, k) for k in ("face_x", "face_y", "face_w", "face_h"))
        (x1, y1), (x2, y2) = at((x, y)), at((x + w, y + h))
        o.box((x1, y1, x2 - x1, y2 - y1), B.AZURE)
        o.chip(x1 - off, y1 - off, "Face", box=(x1, y1, x2 - x1, y2 - y1))
    pc = num(r, "phone_conf")
    if pc is not None and pc >= cfg.phone_conf:
        x, y, w, h = (num(r, k) for k in ("phone_x", "phone_y", "phone_w", "phone_h"))
        (x1, y1), (x2, y2) = at((x, y)), at((x + w, y + h))
        o.box((x1, y1, x2 - x1, y2 - y1), B.PINK)
        o.chip(x1 - off, y1 - off, [("Phone", "SemiBold", T.TEXT), (f"{pc:.0f}%", "Bold", T.TEXT)],
               box=(x1, y1, x2 - x1, y2 - y1))
    return B.to_bgr(o.render())


def panel2(frame, r, rect, neutral):
    tile, at, s = view(frame, rect, (CW, CH))
    if r["face"] != "1" or num(r, "lx0") is None:
        return tile
    pts = [at((num(r, f"lx{i}"), num(r, f"ly{i}"))) for i in range(68)]
    for p in pts:
        dot(tile, p, 4, B.AZURE)
    pitch, yaw = num(r, "pitch_deg"), num(r, "yaw_deg")
    if pitch is not None:
        L = 0.9 * num(r, "face_h") * s
        dp, dy = pitch - neutral[0], yaw - neutral[1]
        nose = pts[30]
        tip = (int(nose[0] - L * np.sin(np.radians(dy))), int(nose[1] - L * np.sin(np.radians(dp))))
        cv2.arrowedLine(tile, nose, tip, bgr(T.BG), 9, cv2.LINE_AA, tipLength=0.2)
        cv2.arrowedLine(tile, nose, tip, bgr(T.TEXT), 4, cv2.LINE_AA, tipLength=0.2)
        text(tile, (18, CH - 18), f"yaw {dy:+.0f}°   pitch {dp:+.0f}°  from the driver's neutral",
             F_SMALL, T.TEXT, anchor="lb", bg=T.BG, pad=8)
    return tile


def bar(img, x, y, w, label, p, thr):
    h = 26
    text(img, (x, y - 10), label, F_SMALL, T.TEXT_2, anchor="lb")
    cv2.rectangle(img, (x, y), (x + w, y + h), bgr(T.CARD), -1)
    if p is not None:
        cv2.rectangle(img, (x, y), (x + int(w * p), y + h), bgr(T.TEXT), -1)      # a bar, never a state fill
        text(img, (x + w, y - 10), f"{p:.2f}", F_VAL, T.WARN if p > thr else T.TEXT, anchor="rb")   # past the line: amber
    tx = x + int(w * thr)
    cv2.line(img, (tx, y - 6), (tx, y + h + 6), bgr(T.TEXT), 2, cv2.LINE_AA)


def panel3(frame, r, cfg):
    tile = np.full((CH, CW, 3), bgr(T.PANEL), np.uint8)
    side = 320
    ox, oy = 24, (CH - side) // 2 + 30
    if r["face"] == "1":
        x, y, w, h = (int(round(num(r, k))) for k in ("face_x", "face_y", "face_w", "face_h"))
        x0, y0 = max(0, x), max(0, y)
        crop = frame[y0:y + h, x0:x + w]
        if crop.size:
            inp = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
            tile[oy:oy + side, ox:ox + side] = cv2.resize(inp, (side, side), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(tile, (ox - 2, oy - 2), (ox + side + 1, oy + side + 1), bgr(T.LINE), 2)
    text(tile, (ox, oy + side + 12), "128 × 128 input", F_SMALL, T.TEXT_2)
    bx, bw = ox + side + 40, CW - (ox + side + 40) - 28
    bar(tile, bx, oy + 60, bw, "eyes closed", num(r, "eye_closed_p"), cfg.eye_closed_p)
    bar(tile, bx, oy + 180, bw, "sunglasses", num(r, "sunglasses_p"), cfg.sunglasses_p)
    text(tile, (bx, oy + 250), "white tick: the 0.5 line", F_SMALL, T.TEXT_2)
    return tile


def panel4(frame, r, st, cfg, hud):
    sc = scene(r, st, cfg)
    sc["clock"] = clock_text(st.t)
    out = blend(frame.copy(), hud.render(sc))
    fh, fw = out.shape[:2]
    s = min(CW / fw, CH / fh)
    small = cv2.resize(out, (int(fw * s), int(fh * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((CH, CW, 3), bgr(T.BG), np.uint8)
    y0, x0 = (CH - small.shape[0]) // 2, (CW - small.shape[1]) // 2
    tile[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--still", type=float, default=None, help="also write a PNG at this time")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()

    cfg = parse_overrides(a.set)
    rows = list(csv.DictReader(open(a.frames)))
    cap = ClipCapture(os.path.expanduser(a.video))
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    sel = [r for r in rows if float(r["t_s"]) >= a.start and (a.end is None or float(r["t_s"]) <= a.end)]
    scene_r, head_r = framing(sel, fw, fh)
    hud = Hud(fw, fh)
    m = DriverMonitor(cfg)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # OpenCV's own H.264 writer (VideoToolbox on macOS): no ffmpeg binary needed
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    if not vw.isOpened():
        vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    shade = BugShade()
    n = 0
    still_done = a.still is None
    first = next((int(r["frame"]) for r in rows if float(r["t_s"]) >= a.start), 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    fi = first - 1
    for r in rows:
        st = m.update(signals(r))      # replay from the start so calibration and timers are real
        t = float(r["t_s"])
        if t < a.start:
            continue
        if a.end is not None and t > a.end:
            break
        target = int(r["frame"])
        while fi < target:
            ok, frame = cap.read()
            fi += 1
            if not ok:
                raise SystemExit(f"video ended at frame {fi}")
        neutral = m.neutral or (num(r, "pitch_deg") or 0.0, num(r, "yaw_deg") or 0.0)
        tiles = [panel1(frame, r, scene_r, cfg), panel2(frame, r, head_r, neutral),
                 panel3(frame, r, cfg), panel4(frame, r, st, cfg, hud)]
        can = np.full((H, W, 3), bgr(T.BG), np.uint8)
        for k, tl in enumerate(tiles):
            x, y = G + (k % 2) * (CW + G), G + (k // 2) * (CH + G)
            chip(tl, k)
            can[y:y + CH, x:x + CW] = tl
        can = mark_bgr(can, shade)
        vw.write(can)
        if not still_done and t >= a.still:
            cv2.imwrite(os.path.splitext(a.out)[0] + ".png", can)
            still_done = True
        n += 1
    vw.release()
    print(f"{a.out}: {n} frames at {fps:.2f} fps; alerts {[(e.kind, round(e.t, 2)) for e in m.events]}")


if __name__ == "__main__":
    main()
