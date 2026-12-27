#!/usr/bin/env python3
"""Contact sheets for hand-labelling event starts: frames around each cue, time-stamped.

For each event in cues.csv, a sheet of the face region from 0.3 s before the cue beep to
1.5 s after it, every 2nd frame, each tile stamped with its video time. The labeller
picks the first tile where the movement (eyes closing, head turning, hand rising)
starts and writes that time as start_s in labels.csv (SD 202 1.1: T_away / T_close).

usage: label_strips.py VIDEO FRAMES.csv CUES.csv OUTDIR
"""
import csv, os, sys
import cv2
import numpy as np

video, frames_csv, cues_csv, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
rows = list(csv.DictReader(open(frames_csv)))
ts = np.array([float(r["t_s"]) for r in rows])
cap = cv2.VideoCapture(video)
for cue in csv.DictReader(open(cues_csv)):
    if cue["expect"] == "none" and cue["kind"] not in ("eyes_closed", "head_away", "glance"):
        continue
    go = float(cue["cue_go_s"])
    idx = np.flatnonzero((ts >= go - 0.3) & (ts <= go + 1.5))[::2]
    faces = [rows[i] for i in idx if rows[i]["face"] == "1"]
    if not faces:
        continue
    # one crop window for the whole sheet: the union of the face boxes, padded
    x0 = min(float(r["face_x"]) for r in faces); y0 = min(float(r["face_y"]) for r in faces)
    x1 = max(float(r["face_x"]) + float(r["face_w"]) for r in faces)
    y1 = max(float(r["face_y"]) + float(r["face_h"]) for r in faces)
    pad = 0.4 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(x1 + pad), int(y1 + pad)
    tiles = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(rows[i]["frame"]))
        ok, img = cap.read()
        if not ok:
            continue
        t = cv2.resize(img[y0:y1, x0:x1], (240, 240))
        cv2.putText(t, f"{ts[i]:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(t, f"{ts[i]:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 7:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + 7]) for k in range(0, len(tiles), 7)])
    out = os.path.join(outdir, f"{cue['id']}.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out, f"cue {go:.2f} s")
