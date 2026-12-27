"""Picture the NPU-vs-CPU output diff (M7) instead of only quoting its numbers.

Reads the two per-frame CSVs that `bench_board.sh` wrote for the same clip, one from the
NPU and one from IMSDK's CPU runtime, and renders:

  - `npu-vs-cpu-landmarks.png`: one frame with both sets of 68 landmarks, NPU as azure
    dots and CPU as bone rings, plus a zoom on the eyes. The frame is the one whose mean
    landmark gap is closest to the clip's median, so it is a typical frame, not the best.
  - `npu-vs-cpu-eye-timeline.png`: face_attrib_net's eye-closed score from both backends
    over the clip, the 0.5 decision line, and the frames where they land on opposite sides.

    .venv/bin/python scripts/render_backend_diff.py \
        --video ~/Datasets/driver-monitoring/dev/sample03_6s.mp4 \
        --npu results/bench/diff_npu.csv --cpu results/bench/diff_cpu.csv -o results/visuals
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from brand_v4 import ACCENT, AZURE, HAZE, INK, LINE, TEXT, TEXT_2, L, axis_name, brand_chart, ground, hexc, \
    tick_size, typo

EYES = list(range(36, 48))


def load(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        if r["face"] != "1":
            rows.append(None)
            continue
        lm = np.array([[float(r[f"lx{i}"]), float(r[f"ly{i}"])] for i in range(68)])
        rows.append({"frame": int(r["frame"]), "t": float(r["t_s"]), "lm": lm,
                     "eye": float(r["eye_closed_p"]),
                     "box": tuple(float(r[k]) for k in ("face_x", "face_y", "face_w", "face_h"))})
    return rows


def read_frame(video: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"cannot read frame {index} of {video}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_points(d: ImageDraw.ImageDraw, pts, scale, off, npu: bool, r: float):
    """NPU: azure dots with an ink edge; CPU: bone rings (footage colours, never the accent)."""
    for x, y in pts:
        cx, cy = (x - off[0]) * scale, (y - off[1]) * scale
        if npu:
            d.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], fill=INK)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=AZURE)
        else:
            rr = r + 3
            d.ellipse([cx - rr - 1, cy - rr - 1, cx + rr + 1, cy + rr + 1], outline=INK, width=4)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=TEXT, width=2)


def crop_panel(img, center, half, size, pts_npu, pts_cpu, r):
    cx, cy = center
    x0, y0 = int(cx - half), int(cy - half)
    pad = np.zeros((img.shape[0] + 4 * half, img.shape[1] + 4 * half, 3), np.uint8)
    pad[2 * half:2 * half + img.shape[0], 2 * half:2 * half + img.shape[1]] = img
    crop = pad[y0 + 2 * half:y0 + 4 * half, x0 + 2 * half:x0 + 4 * half]
    scale = size / (2 * half)
    tile = Image.fromarray(cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC))
    d = ImageDraw.Draw(tile)
    draw_points(d, pts_cpu, scale, (x0, y0), False, r)
    draw_points(d, pts_npu, scale, (x0, y0), True, r)
    return tile


def landmarks_png(video, npu, cpu, out, stats):
    """1600 x 1200 on the low ground: the chart head, two square crops in a 1 px hairline, a
    legend, the footnote with the mark."""
    gaps = [np.linalg.norm(a["lm"] - b["lm"], axis=1).mean() if a and b else np.nan
            for a, b in zip(npu, cpu)]
    med = np.nanmedian(gaps)
    i = int(np.nanargmin(np.abs(np.array(gaps) - med)))
    a, b = npu[i], cpu[i]
    img = read_frame(video, a["frame"])

    W, H = 1600, 1200
    can = ground((W, H), "low")
    d = ImageDraw.Draw(can)
    p = L.pal()
    m = round(W * 0.0525)
    top = L._chart_head(d, W, H, m, None, ["Same face, two backends"],
                        f"68 landmarks from the NPU and the CPU, {stats['mean']:.1f} px apart on average", p)
    hair_y, fy = L._chart_foot(d, W, H, m, [f"Frame {a['frame']} of {len(npu)}: gap {gaps[i]:.1f} px, the clip's median frame",
                                            f"90% of points within {stats['p90']:.1f} px"], p)
    gap = 48
    size = (W - 2 * m - gap) // 2
    y = round(top + 56)
    bx, by, bw, bh = a["box"]
    c = (bx + bw / 2, by + bh / 2)
    half = int(max(bw, bh) * 0.62)
    face = crop_panel(img, c, half, size, a["lm"], b["lm"], 4)
    ec = np.vstack([a["lm"][EYES], b["lm"][EYES]])
    ehalf = int(np.ptp(ec[:, 0]) * 0.62)
    eyes = crop_panel(img, ec.mean(axis=0), ehalf, size, a["lm"][EYES], b["lm"][EYES], 7)
    ls = round(L.CHART_NAME)
    for k, (tile, name) in enumerate(((face, "Whole face"), (eyes, "Eyes, zoomed in"))):
        x = m + k * (size + gap)
        can.paste(tile, (x, y))
        d.rectangle([x - 1, y - 1, x + size, y + size], outline=LINE, width=1)
        typo.put(d, (x, y + size + 30 + typo.CAP * ls), name, "Bold", ls, fill=TEXT)
    ly = y + size + 30 + typo.CAP * ls + 64
    x = m
    d.ellipse([x, ly - 10, x + 20, ly + 10], fill=AZURE)
    x += 36 + typo.put(d, (x + 36, ly + typo.CAP * ls / 2), "NPU (HTP, w8a8)", "SemiBold", ls, fill=TEXT) + 64
    d.ellipse([x, ly - 13, x + 26, ly + 13], outline=TEXT, width=2)
    typo.put(d, (x + 42, ly + typo.CAP * ls / 2), "CPU (IMSDK runtime, same model)", "SemiBold", ls, fill=TEXT)
    L._sheet_mark(can, W, m, fy, False)
    can.save(out, optimize=True)
    print(out)
    return a["frame"], gaps[i]


def timeline_png(npu, cpu, out, thr=0.5):
    t = np.array([r["t"] for r in npu if r])
    pn = np.array([r["eye"] for r in npu if r])
    pc = np.array([r["eye"] for r in cpu if r])
    flip = (pn > thr) != (pc > thr)

    def plot(fig, ax):
        ax.axhline(thr, color=hexc(HAZE), lw=1.5, ls=(0, (6, 4)))
        ax.text(t[-1] + 0.55, thr + 0.03, "closed above 0.5", color=hexc(TEXT_2), ha="right", fontsize=tick_size())
        for x in t[flip]:
            ax.axvspan(x - 0.02, x + 0.02, color=hexc(HAZE), alpha=0.45, lw=0, zorder=0)
        ax.plot(t, pc, color=hexc(TEXT), lw=2.5, ls=(0, (4, 3)))
        ax.plot(t, pn, color=hexc(ACCENT), lw=3)
        ax.text(t[-1] + 0.08, pn[-1], "NPU", color=hexc(ACCENT), fontsize=L.CHART_NAME * 0.72, va="center", weight="bold")
        ax.text(t[-1] + 0.08, pc[-1] - 0.1, "CPU", color=hexc(TEXT), fontsize=L.CHART_NAME * 0.72, va="center", weight="bold")
        ax.set_xlim(0, t[-1] + 0.6)
        ax.set_ylim(0, 1.02)
        axis_name(ax, "seconds", "x")
        axis_name(ax, "eye-closed score", "y")

    lo, hi = min(pn[flip].min(), pc[flip].min()), max(pn[flip].max(), pc[flip].max())
    brand_chart(out, "Eye-closed score: NPU vs CPU",
                f"They disagree on {int(flip.sum())} of {len(t)} frames (shaded bands), all with scores between {lo:.2f} and {hi:.2f}",
                ["The same 6-second clip through both backends", "results/bench/diff_*.csv"], plot,
                left=130, bottom_pad=120, right=40)
    return int(flip.sum()), len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--npu", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("-o", "--out", default="results/visuals")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    npu, cpu = load(a.npu), load(a.cpu)
    gaps = np.concatenate([np.linalg.norm(x["lm"] - y["lm"], axis=1) for x, y in zip(npu, cpu) if x and y])
    stats = {"mean": gaps.mean(), "p90": np.percentile(gaps, 90)}
    f, g = landmarks_png(os.path.expanduser(a.video), npu, cpu, os.path.join(a.out, "npu-vs-cpu-landmarks.png"), stats)
    k, n = timeline_png(npu, cpu, os.path.join(a.out, "npu-vs-cpu-eye-timeline.png"))
    print(f"landmarks: mean {stats['mean']:.2f} px, p90 {stats['p90']:.2f} px; shown frame {f} ({g:.2f} px)")
    print(f"eye state differs on {k} of {n} frames")


if __name__ == "__main__":
    main()
