#!/usr/bin/env python3
"""Compare two per-frame CSVs of the same clip (NPU against CPU): signals, then decisions.

The dragonwing rule: a delegate can be fast and wrong, so diff its outputs against a CPU
run before trusting it. Per-model agreement is not enough when stages feed each other
(a box that moves by a pixel moves the crop), so this also replays both through the
driver-state rules and compares the alerts.

usage: compare_backends.py NPU.csv CPU.csv
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_state import Config
from replay import replay

a, b = (pd.read_csv(p) for p in sys.argv[1:3])
n = min(len(a), len(b))
a, b = a.iloc[:n], b.iloc[:n]
both = (a.face == 1) & (b.face == 1)
print(f"frames {n}, face in both {int(both.sum())}, face in one only {int(((a.face == 1) ^ (b.face == 1)).sum())}")
for col, unit in (("face_x", "px"), ("face_y", "px"), ("face_w", "px"), ("pitch_deg", "deg"),
                  ("yaw_deg", "deg"), ("eye_closed_p", ""), ("sunglasses_p", "")):
    d = (a[col] - b[col])[both].abs()
    print(f"{col:13s} |NPU-CPU| mean {d.mean():.3f} {unit}  p90 {d.quantile(0.9):.3f}  max {d.max():.3f}")
ec = ((a.eye_closed_p > 0.5) != (b.eye_closed_p > 0.5))[both]
print(f"eye state (p > 0.5) differs on {int(ec.sum())} of {int(both.sum())} frames")
lx = [f"lx{k}" for k in range(68)]; ly = [f"ly{k}" for k in range(68)]
d = np.hypot(a.loc[both, lx].values - b.loc[both, lx].values, a.loc[both, ly].values - b.loc[both, ly].values)
print(f"landmarks     mean {d.mean():.2f} px  p90 {np.quantile(d, 0.9):.2f} px")
ea = [(e.kind, round(e.t, 2)) for e in replay(sys.argv[1], Config()).events]
eb = [(e.kind, round(e.t, 2)) for e in replay(sys.argv[2], Config()).events]
print("alerts NPU:", ea)
print("alerts CPU:", eb)
