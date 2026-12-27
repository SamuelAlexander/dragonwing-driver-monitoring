#!/usr/bin/env python3
"""How often each alert and notice fires on the held-out DMD drivers, with the shipped limits.

Counts everything the rules raise, right or wrong, also what eval_dmd_all.py doesn't score:
"driver unresponsive" and the "eyes not visible" notice. unresponsive_on_road: those with no
not_looking_road and no closed-eye label in the 3.5 s before them, in sessions with gaze labels.
Writes results/dmd/shipped/alert_counts.csv.    usage: .venv/bin/python scripts/dmd_count_alerts.py
"""
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

from driver_state import Config
from eval_dmd import load_actions
from eval_dmd_all import DMD, intervals, labels_for, session

KINDS = ["distraction", "microsleep", "sleep", "unresponsive", "phone", "eyes_unavailable"]


def count(path):
    stem = os.path.basename(path).replace("_frames.csv", "")
    labels = labels_for(stem)
    if stem.startswith("gA_") or not labels:
        return None
    s = session(path, labels, Config())
    acts, t = load_actions(labels), [float(r["t_s"]) for r in csv.DictReader(open(path))]
    near = intervals(acts, ("gaze_on_road/not_looking_road", "eyes_state/close"))
    at = lambda i: t[min(i, len(t) - 1)]
    ok = lambda ft: any(at(a) - .5 <= ft and at(b) >= ft - 3.5 for a, b in near)
    gaze = any(k.startswith("gaze_on_road/") for k in acts)
    lone = sum(1 for ft, k in s["_fired"] if k == "unresponsive" and gaze and not ok(ft))
    return [stem, s["minutes"], *(s["alerts"].get(k, 0) for k in KINDS), lone, round(s["eyes_available_rate"], 4)]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        rows = [r for r in ex.map(count, sorted(glob.glob(f"{DMD}/frames/*_frames.csv"))) if r]
    total = ["all", round(sum(r[1] for r in rows), 2), *(sum(r[i] for r in rows) for i in range(2, 9)), ""]
    with open("results/dmd/shipped/alert_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "minutes", *KINDS, "unresponsive_on_road", "eyes_available_rate"])
        w.writerows([*rows, total])
    print(len(rows), "sessions", dict(zip([*KINDS, "unresponsive_on_road"], total[2:9])))
