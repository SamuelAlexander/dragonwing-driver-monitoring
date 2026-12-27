"""The head-pitch gate trade-off on DMD's held-out drivers: microsleep recall against false
microsleeps where nobody acts drowsy.

The eye rules count closed eyes only with the head within eye_pitch_gate_deg below its neutral
pitch, because looking down lowers the lids and face_attrib_net then reads "closed". DMD's acted
microsleeps (session s5) nod the head down, so the gate costs recall; DMD's distraction sessions
(s1 driving, s2 parked) have nobody acting drowsy, so every microsleep alert there is false (column
false_during_phone_use: those with a labelled texting or phone call from 1.5 s before to 0.5 s after). Everything else uses the tuned set.

    .venv/bin/python scripts/dmd_sweep.py     # -> results/dmd/pitch_sweep.csv
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np

from driver_state import DriverMonitor
from eval_dmd import load_actions
from eval_dmd_all import DMD, intervals, labels_for
from replay import parse_overrides, signals

TUNED = ["eye_grace_s=0.2", "sunglasses_on_s=3.0", "eye_pitch_gate_up_deg=20"]
GATES = (4, 8, 12, 16, 20)


def main():
    data = []
    for f in sorted(glob.glob(f"{DMD}/frames/*_frames.csv")):
        stem = os.path.basename(f)[:-len("_frames.csv")]
        if stem.startswith("gA_") or not labels_for(stem):        # gA is the dev split
            continue
        rows = list(csv.DictReader(open(f)))
        acts = load_actions(labels_for(stem))
        phone = intervals(acts, tuple(k for k in acts if "texting" in k or "phonecall" in k))
        data.append((stem, [signals(r) for r in rows], acts,
                     np.array([float(r["t_s"]) for r in rows]), phone))
    out = []
    for g in GATES:
        hit = ev = fa = fa_phone = 0
        hours = 0.0
        for stem, sig, acts, t, phone in data:
            m = DriverMonitor(parse_overrides(TUNED + [f"eye_pitch_gate_deg={g}"]))
            calib = [m.update(s).calibrated for s in sig]
            fired = [e.t for e in m.events if e.kind == "microsleep"]
            if stem.split("_")[2] == "s5":
                for a, b in intervals(acts, ("eyes_state/close",)):
                    b = min(b, len(t) - 1)
                    if t[b] - t[a] < 1.5 or not calib[a]:
                        continue
                    ev += 1
                    hit += any(t[a] <= x <= t[b] + 0.5 for x in fired)
            else:
                fa += len(fired)
                for x in fired:                  # texting or a call from 1.5 s before to 0.5 s after
                    i = int(np.argmin(np.abs(t - x)))
                    fa_phone += any(a - 45 <= i <= b + 15 for a, b in phone)
                hours += (t[-1] - t[0]) / 3600
        out.append({"pitch_gate_deg": g, "closures": ev, "microsleep_fired": hit,
                    "recall": round(hit / ev, 4), "false_microsleeps": fa, "false_during_phone_use": fa_phone,
                    "no_drowsiness_hours": round(hours, 3), "false_per_hour": round(fa / hours, 2)})
        print(out[-1])
    os.makedirs("results/dmd", exist_ok=True)
    with open("results/dmd/pitch_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
