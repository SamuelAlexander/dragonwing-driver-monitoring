#!/usr/bin/env python3
"""Render overlay stills on the Mac from a per-frame CSV and its video (CPU blend).

usage: render_stills.py FRAMES.csv VIDEO OUTDIR T1 [T2 ...]   (times in seconds)
"""
import csv, os, sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_state import Config, DriverMonitor
from clipcap import ClipCapture
from brandmark import mark_bgr, mark_file
from hud import Hud, blend, clock_text
from replay import signals
from scene import scene

frames_csv, video, outdir, *times = sys.argv[1:]
times = sorted(float(t) for t in times)
os.makedirs(outdir, exist_ok=True)
cfg = Config(); m = DriverMonitor(cfg)
cap = ClipCapture(video)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
hud = Hud(W, H)
for row in csv.DictReader(open(frames_csv)):
    st = m.update(signals(row))
    if not times:
        break
    if st.t + 1e-6 >= times[0]:
        sc = scene(row, st, cfg); sc["clock"] = clock_text(st.t)
        layer = hud.render(sc)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame"]))
        ok, img = cap.read()
        out = os.path.join(outdir, f"still_{times[0]:07.2f}.jpg")
        cv2.imwrite(out, mark_bgr(blend(img, layer)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out, st.alerts, round(st.away_s, 1), round(st.closed_s, 1))
        times.pop(0)
