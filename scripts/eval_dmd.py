"""Per-frame accuracy against DMD's labels: eye state, phone use, eyes on the road.

DMD (Vicomtech's Driver Monitoring Dataset, CC BY-NC-ND 4.0) labels every face-camera
frame with an eye state, and every frame with a driver action and whether the gaze is on
the road. Its annotation files are OpenLABEL/VCD JSON: each action has a type such as
"eyes_state/close" or "driver_actions/phonecall_right" and a list of frame intervals.
Label names follow the annotation tool's configs (annotation-tool/config_*.json in
https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset).

Our side is the per-frame CSV from `dms_frames.py` on that session's face-camera video.
Three comparisons, each only on frames that both sides can judge:

  eyes    face_attrib_net eye_closed_p > 0.5 against "open" / "close" (the transition labels
          "opening", "closing" and "undefined" are left out)
  phone   phone_conf >= 35 against phonecall_* and texting_* (recall), and against
          safe_drive (false positives)
  road    the rules' off_road against gaze_on_road looking_road / not_looking_road

Only numbers and charts from DMD are published, never its frames (the ND clause).

    .venv/bin/python scripts/eval_dmd.py --frames results/dmd/gA_1_s1_frames.csv \
        --labels ~/Datasets/driver-monitoring/dmd/.../gA_1_s1_..._ann_drowsiness.json \
                 ~/Datasets/driver-monitoring/dmd/.../gA_1_s1_..._ann_distraction.json \
        --shift 0 -o results/dmd/gA_1_s1.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from driver_state import DriverMonitor
from replay import parse_overrides, signals


def load_actions(paths: list[str]) -> dict[str, list[tuple[int, int]]]:
    """type -> [(frame_start, frame_end)], inclusive, from one or more VCD/OpenLABEL files."""
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for p in paths:
        doc = json.load(open(os.path.expanduser(p)))
        root = doc.get("openlabel") or doc.get("vcd") or doc
        for a in (root.get("actions") or {}).values():
            typ = a.get("type") or a.get("name")
            for iv in a.get("frame_intervals", []):
                out[typ].append((int(iv["frame_start"]), int(iv["frame_end"])))
    return out


def per_frame(actions, prefix: str, n: int) -> list[str | None]:
    """The label of each frame for one level (e.g. "eyes_state"), None where unlabelled."""
    lab: list[str | None] = [None] * n
    for typ, ivs in actions.items():
        level, _, name = typ.rpartition("/")
        if level.split("/")[-1] != prefix:
            continue
        for a, b in ivs:
            for i in range(max(0, a), min(n, b + 1)):
                lab[i] = name
    return lab


def rates(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "accuracy": (tp + tn) / max(1, tp + fp + fn + tn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--shift", type=int, default=0,
                    help="label frame = our frame + shift (DMD streams can be offset)")
    ap.add_argument("--set", nargs="*")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.frames)))
    m = DriverMonitor(parse_overrides(a.set))
    off_road = [m.update(signals(r)).off_road for r in rows]
    acts = load_actions(a.labels)
    n = max([len(rows) + abs(a.shift)] + [b + 1 for ivs in acts.values() for _, b in ivs])
    eyes = per_frame(acts, "eyes_state", n)
    action = per_frame(acts, "driver_actions", n)
    gaze = per_frame(acts, "gaze_on_road", n)

    c = {k: [0, 0, 0, 0] for k in ("eyes", "phone", "road")}   # tp fp fn tn
    phone_on_safe = [0, 0]
    for i, r in enumerate(rows):
        j = i + a.shift
        if not 0 <= j < n:
            continue
        face = r["face"] == "1"
        if face and r["eye_closed_p"] and eyes[j] in ("open", "close"):
            pred, truth = float(r["eye_closed_p"]) > 0.5, eyes[j] == "close"
            c["eyes"][0 if pred and truth else 1 if pred else 2 if truth else 3] += 1
        pc = float(r["phone_conf"]) if r.get("phone_conf") else 0.0
        if action[j] is not None:
            pred = pc >= 35.0
            truth = action[j].startswith(("phonecall", "texting"))
            if truth or action[j] == "safe_drive":
                c["phone"][0 if pred and truth else 1 if pred else 2 if truth else 3] += 1
            if action[j] == "safe_drive":
                phone_on_safe[0] += pred
                phone_on_safe[1] += 1
        if gaze[j] in ("looking_road", "not_looking_road") and m.neutral is not None:
            pred, truth = off_road[i], gaze[j] == "not_looking_road"
            c["road"][0 if pred and truth else 1 if pred else 2 if truth else 3] += 1

    res = {"frames": a.frames, "labels": a.labels, "shift": a.shift,
           **{k: rates(*v) for k, v in c.items()},
           "phone_false_positive_rate_safe_drive": phone_on_safe[0] / max(1, phone_on_safe[1]),
           "label_types": sorted(acts)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for k in ("eyes", "phone", "road"):
        v = res[k]
        print(f"{k:5s} frames {v['tp'] + v['fp'] + v['fn'] + v['tn']:6d}  accuracy {v['accuracy']:.3f}  "
              f"precision {v['precision'] if v['precision'] is None else round(v['precision'], 3)}  "
              f"recall {v['recall'] if v['recall'] is None else round(v['recall'], 3)}")


if __name__ == "__main__":
    main()
