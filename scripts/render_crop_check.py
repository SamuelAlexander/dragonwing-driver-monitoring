#!/usr/bin/env python3
"""Face-crop check sheet: is the whole face, both eyes included, inside the crop the face models get?

The pipeline crops the face_det_lite box (qtimlvconverter roi mode) and resizes it to
facemap_3dmm's and face_attrib_net's input; the boxes are square, so nothing is stretched.
For each clip this picks the frames where the crop is most likely to fail (eyes closed, head
turned furthest, head lowest, a phone found, plus one ordinary frontal frame) and shows each
one twice: the scene around the face with the box and landmarks, and the crop as the models
get it, with the scores they returned.

usage: render_crop_check.py OUT.png --clip VIDEO FRAMES.csv NAME [--clip ...]
"""
from __future__ import annotations

import argparse, csv, os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_tokens as T
from clipcap import ClipCapture

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "assets", "fonts")
CTX, CROP, G, PAD = 300, 200, 16, 28      # scene tile, crop tile, gap, page margin


def font(w, s):
    return ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{w}.ttf"), s)


F_TITLE, F_ROW, F_TAG, F_VAL = font("ExtraBold", 34), font("Bold", 26), font("Bold", 20), font("SemiBold", 18)


def f(r, k):
    v = r.get(k)
    return float(v) if v not in ("", None) else None


def pick(rows):
    """(tag, row) for the frames most likely to break the crop."""
    face = [r for r in rows if r["face"] == "1" and f(r, "eye_closed_p") is not None]
    if not face:
        return []
    out, used = [], set()

    def add(tag, r):
        if r is not None and r["frame"] not in used:
            used.add(r["frame"]); out.append((tag, r))

    frontal = [r for r in face if abs(f(r, "yaw_deg") or 0) < 15]
    add("frontal, lowest eye-closed score", min(frontal or face, key=lambda r: f(r, "eye_closed_p")))
    add("highest eye-closed score", max(face, key=lambda r: f(r, "eye_closed_p")))
    add("largest |yaw|", max(face, key=lambda r: abs(f(r, "yaw_deg") or 0)))
    add("lowest pitch", min(face, key=lambda r: f(r, "pitch_deg") or 0))
    phones = [r for r in rows if f(r, "phone_conf")]
    add("strongest phone box", max(phones, key=lambda r: f(r, "phone_conf")) if phones else None)
    return out


def grab(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, img = cap.read()
    return img if ok else None


def tiles(img, r):
    """Scene tile (face box, landmarks, phone box; black where it runs off the frame) and the
    model's crop rebuilt from the decoded frame with PIL (the board crops the NV12 frame itself)."""
    H, W = img.shape[:2]
    x, y, w, h = (f(r, k) for k in ("face_x", "face_y", "face_w", "face_h"))
    rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    crop = rgb.crop((int(x), int(y), int(x + w), int(y + h))).resize((CROP, CROP), Image.BILINEAR)
    d = ImageDraw.Draw(rgb)
    lw = max(2, round(W / 640))
    d.rectangle([x, y, x + w, y + h], outline=T.ACCENT_LINE, width=lw)
    for k in range(68):
        lx, ly = f(r, f"lx{k}"), f(r, f"ly{k}")
        if lx is not None:
            d.ellipse([lx - lw, ly - lw, lx + lw, ly + lw], fill=T.TEXT)
    if f(r, "phone_conf"):
        px, py, pw, ph = (f(r, k) for k in ("phone_x", "phone_y", "phone_w", "phone_h"))
        d.rectangle([px, py, px + pw, py + ph], outline=T.WARN, width=lw)
    s = max(w, h) * 1.25                           # context: the box plus a quarter around it
    cx, cy = x + w / 2, y + h / 2
    ctx = rgb.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((CTX, CTX), Image.BILINEAR)
    return ctx, crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clip", nargs=3, action="append", metavar=("VIDEO", "FRAMES", "NAME"), required=True)
    a = ap.parse_args()

    clips = []
    for video, frames, name in a.clip:
        rows = list(csv.DictReader(open(frames)))
        clips.append((video, name, pick(rows)))
    cols = max(len(p) for _, _, p in clips)
    tw = CTX + G // 2 + CROP
    row_h = 44 + CTX + 64
    Wp = PAD * 2 + cols * tw + (cols - 1) * G * 2
    Hp = PAD + 56 + len(clips) * (row_h + G) + PAD
    page = Image.new("RGB", (Wp, Hp), T.BG)
    d = ImageDraw.Draw(page)
    d.text((PAD, PAD), "What the face models get: scene with the face box, and the crop itself",
           font=F_TITLE, fill=T.TEXT)
    y0 = PAD + 56
    for video, name, picks in clips:
        cap = ClipCapture(video)
        d.text((PAD, y0 + 6), name, font=F_ROW, fill=T.TEXT)
        for i, (tag, r) in enumerate(picks):
            img = grab(cap, int(r["frame"]))
            if img is None:
                continue
            ctx, crop = tiles(img, r)
            x0 = PAD + i * (tw + G * 2)
            page.paste(ctx, (x0, y0 + 44))
            page.paste(crop, (x0 + CTX + G // 2, y0 + 44))
            d.rectangle([x0 + CTX + G // 2 - 1, y0 + 43, x0 + tw, y0 + 44 + CROP], outline=T.LINE, width=2)
            d.text((x0 + CTX + G // 2, y0 + 44 + CROP + 8), "model input", font=F_VAL, fill=T.TEXT_2)
            d.text((x0, y0 + 44 + CTX + 8), f"{tag}  ·  {float(r['t_s']):.1f} s", font=F_TAG, fill=T.TEXT)
            d.text((x0, y0 + 44 + CTX + 34),
                   f"eye closed {f(r, 'eye_closed_p'):.2f}   sunglasses {f(r, 'sunglasses_p'):.2f}   "
                   f"yaw {f(r, 'yaw_deg') or 0:.0f}°  pitch {f(r, 'pitch_deg') or 0:.0f}°",
                   font=F_VAL, fill=T.TEXT_2)
        y0 += row_h + G
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    page.save(a.out)
    print(f"{a.out}: {len(clips)} clips, {sum(len(p) for _, _, p in clips)} frames")


if __name__ == "__main__":
    main()
