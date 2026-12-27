"""Every DMD session we ran, against DMD's own labels: per-frame signals and whole alerts.

Inputs (never in the repo, DMD is CC BY-NC-ND):
  ~/Datasets/driver-monitoring/dmd/frames/<gX_N_sK>_frames.csv   from run_dmd_board.sh
  ~/Datasets/driver-monitoring/dmd/keep/dmd/gX/N/sK/*_ann_*.json  DMD's OpenLABEL labels
Output: aggregates only, results/dmd/summary.json and results/dmd/sessions.csv.

Per frame (the face camera's labels have frame_shift 0, so our frame i is DMD's frame i):
  eyes     face_attrib_net eye_closed_p > 0.5 vs eyes_state open/close, on frames with a face
           (opening/closing are left out). Also by DMD's glasses flag via sunglasses_p.
  road     the rules' off_road vs gaze_on_road looking_road / not_looking_road, after calibration
  phone    a YOLOX cell phone box >= 35 vs driver_actions phonecall_* / texting_* (and safe_drive)
  yawn     mouth_open (inner-lip gap over mouth width) > 0.3 vs yawning/* (report only)

Per alert, replaying DriverMonitor with the shipped thresholds:
  microsleep  each labelled eye closure of 1.5 s or more (DE 1.3.3) should fire it while the
              eyes are still closed (+0.5 s); latency from the closure's first frame.
  distraction each not_looking_road stretch of 3.0 s or more (DE 1.2.1) should fire it.
  phone       each phonecall/texting action of 10 s or more should fire it (10 s within 30 s).
  An alert is false when no matching label is near it: microsleep/sleep with no "close" or
  "closing" frame in the 2 s before it, distraction with no not_looking_road frame in the
  3.5 s before it, phone with no phonecall/texting frame in the 30 s before it.

    .venv/bin/python scripts/eval_dmd_all.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from driver_state import Config, DriverMonitor
from eval_dmd import load_actions, per_frame, rates
from replay import parse_overrides, signals

DMD = os.path.expanduser("~/Datasets/driver-monitoring/dmd")
STEM = re.compile(r"^(g[A-Z]_\d+_s\d)_\d{4}-(\d\d)-(\d\d)T(\d\d);(\d\d)")


def dmd_stem(name: str) -> str:
    """'gF_23_s2_2019-03-08T09;21;03+01;00_rgb_face.mp4' -> 'gF_23_s2_0308T0921'. Groups recorded
    twice (morning and afternoon) have two recordings per session; the time tells them apart."""
    m = STEM.match(os.path.basename(name))
    return f"{m[1]}_{m[2]}{m[3]}T{m[4]}{m[5]}" if m else os.path.basename(name)


def labels_for(stem: str, keep: str = f"{DMD}/keep") -> list[str]:
    g, d, s = stem.split("_")[:3]
    return [p for p in glob.glob(f"{keep}/dmd/{g}/{d}/{s}/*_ann_*.json") if dmd_stem(p) == stem]


def intervals(actions, typ_prefixes) -> list[tuple[int, int]]:
    """Merged frame intervals of every action whose type starts with one of the prefixes."""
    ivs = sorted(iv for t, v in actions.items() if t.startswith(typ_prefixes) for iv in v)
    out: list[list[int]] = []
    for a, b in ivs:
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def confusion(pairs) -> list[int]:
    c = [0, 0, 0, 0]
    for pred, truth in pairs:
        c[0 if pred and truth else 1 if pred else 2 if truth else 3] += 1
    return c


def session(frames_csv: str, label_paths: list[str], cfg: Config) -> dict:
    rows = list(csv.DictReader(open(frames_csv)))
    acts = load_actions(label_paths)
    n = max([len(rows)] + [b + 1 for v in acts.values() for _, b in v])
    t = np.array([float(r["t_s"]) for r in rows])
    fps = (len(t) - 1) / (t[-1] - t[0])

    def time_of(i):  # label frames past our last frame extrapolate on the same clock
        return t[i] if i < len(t) else t[-1] + (i - len(t) + 1) / fps

    m = DriverMonitor(cfg)
    states = [m.update(signals(r)) for r in rows]
    calib = [s.calibrated for s in states]
    eyes = per_frame(acts, "eyes_state", n)
    gaze = per_frame(acts, "gaze_on_road", n)
    action = per_frame(acts, "driver_actions", n)
    yawn = intervals(acts, ("yawning/",))
    yawn_f = np.zeros(n, bool)
    for a, b in yawn:
        yawn_f[a:b + 1] = True

    face = [r["face"] == "1" for r in rows]
    eye_p = [float(r["eye_closed_p"]) if r["eye_closed_p"] else None for r in rows]
    out = {"session": os.path.basename(frames_csv).replace("_frames.csv", ""),
           "frames": len(rows), "label_frames": n, "fps": round(fps, 2),
           "face_rate": float(np.mean(face)),
           "eyes_available_rate": float(np.mean([s.eyes_available for s in states])),
           "sunglasses_p_median": float(np.median([float(r["sunglasses_p"]) for r in rows
                                                    if r["sunglasses_p"]] or [0])),
           "glasses_p_median": float(np.median([float(r["glasses_p"]) for r in rows
                                                if r.get("glasses_p")] or [0]))}

    out["eyes"] = confusion((eye_p[i] > cfg.eye_closed_p, eyes[i] == "close") for i in range(len(rows))
                            if face[i] and eye_p[i] is not None and eyes[i] in ("open", "close"))
    out["eyes_rules"] = confusion((states[i].eyes_closed, eyes[i] == "close") for i in range(len(rows))
                                  if eyes[i] in ("open", "close"))
    out["road"] = confusion((states[i].off_road, gaze[i] == "not_looking_road") for i in range(len(rows))
                            if calib[i] and gaze[i] in ("looking_road", "not_looking_road"))
    pc = [float(r["phone_conf"]) if r.get("phone_conf") else 0.0 for r in rows]
    out["phone"] = confusion((pc[i] >= cfg.phone_conf, action[i].startswith(("phonecall", "texting")))
                             for i in range(len(rows)) if action[i] and
                             (action[i].startswith(("phonecall", "texting")) or action[i] == "safe_drive"))
    if yawn:
        mo = [float(r["mouth_open"]) if r.get("mouth_open") else 0.0 for r in rows]
        out["yawn"] = confusion((mo[i] > 0.3, bool(yawn_f[i])) for i in range(len(rows)) if face[i])

    # alerts: first firing time of each kind, per episode
    fired: list[tuple[float, str]] = [(e.t, e.kind) for e in m.events]
    closures = [iv for iv in intervals(acts, ("eyes_state/close",))]
    away = intervals(acts, ("gaze_on_road/not_looking_road",))
    phone = intervals(acts, ("driver_actions/phonecall", "driver_actions/texting"))
    t_calib = next((t[i] for i, c in enumerate(calib) if c), None)

    def judge(ivs, kinds, min_s, extra_s):
        res = []
        for a, b in ivs:
            ta, tb = time_of(a), time_of(b)
            if tb - ta + 1 / fps < min_s or t_calib is None or ta < t_calib:
                continue
            hit = [ft for ft, k in fired if k in kinds and ta <= ft <= tb + extra_s]
            res.append({"start_s": round(float(ta), 2), "dur_s": round(float(tb - ta + 1 / fps), 2),
                        "fired": bool(hit), "latency_s": round(float(hit[0] - ta), 2) if hit else None})
        return res

    out["microsleep_events"] = judge(closures, ("microsleep",), cfg.microsleep_s, 0.5)
    out["distraction_events"] = judge(away, ("distraction",), cfg.long_distraction_s, 0.5)
    out["phone_events"] = judge(phone, ("phone",), cfg.phone_accum_s, 1.0)

    def near(ivs, ft, before_s):
        return any(time_of(a) - 0.5 <= ft and time_of(b) >= ft - before_s for a, b in ivs)
    close_or_closing = intervals(acts, ("eyes_state/close", "eyes_state/closing"))
    false = defaultdict(int)
    false_at: list[tuple[float, str]] = []
    has_eyes = any(k.startswith("eyes_state/") for k in acts)
    has_gaze = any(k.startswith("gaze_on_road/") for k in acts)
    for ft, k in fired:     # an alert the session has no labels for is counted as unverified
        if k in ("microsleep", "sleep"):
            if not has_eyes:
                false[f"unverified_{k}"] += 1
            elif not near(close_or_closing, ft, 2.0):
                false[k] += 1; false_at.append((ft, k))
        elif k == "distraction":
            if not has_gaze:
                false[f"unverified_{k}"] += 1
            elif not near(away, ft, 3.5):
                false[k] += 1; false_at.append((ft, k))
        elif k == "phone" and not near(phone, ft, 30.0):
            false[k] += 1; false_at.append((ft, k))
    out["alerts"] = {k: sum(1 for _, kk in fired if kk == k) for k in sorted({k for _, k in fired})}
    out["false_alerts"] = dict(false)
    out["_fired"] = fired                   # (t, kind) of every alert, for dmd_moments.py
    out["_false_at"] = false_at
    out["_yawns"] = [(round(float(time_of(a)), 2), round(float(time_of(b) - time_of(a)), 2)) for a, b in yawn]
    out["_actions"] = [(t, round(float(time_of(a)), 2), round(float(time_of(b) - time_of(a)), 2))
                       for t, ivs in acts.items() if t.startswith("driver_actions/") for a, b in ivs]
    out["minutes"] = round(float(t[-1] - t[0]) / 60, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=f"{DMD}/frames")
    ap.add_argument("--keep", default=f"{DMD}/keep")
    ap.add_argument("-o", "--out", default="results/dmd")
    ap.add_argument("--set", nargs="*", help="override a Config field, e.g. eye_grace_s=0.2")
    ap.add_argument("--only", help="regex on the session name, e.g. '^gA_' (dev) or '^(?!gA_)' (held out)")
    a = ap.parse_args()
    cfg = parse_overrides(a.set)
    sessions = []
    for f in sorted(glob.glob(f"{a.frames}/*_frames.csv")):
        stem = os.path.basename(f).replace("_frames.csv", "")
        if a.only and not re.search(a.only, stem):
            continue
        labels = labels_for(stem, a.keep)
        if not labels:
            print(f"{stem}: no labels, skipped"); continue
        r = session(f, labels, cfg)
        sessions.append(r)
        print(f"{stem}: {r['frames']} frames, eyes {rates(*r['eyes'])['accuracy']:.3f}, "
              f"alerts {r['alerts']}, false {r['false_alerts']}")

    def total(key):
        return rates(*np.sum([s[key] for s in sessions if key in s], axis=0).tolist()) \
            if any(key in s for s in sessions) else None

    def events(key):
        ev = [e for s in sessions for e in s[key]]
        lat = [e["latency_s"] for e in ev if e["fired"]]
        return {"events": len(ev), "fired": sum(e["fired"] for e in ev),
                "latency_median_s": float(np.median(lat)) if lat else None,
                "latency_p90_s": float(np.percentile(lat, 90)) if lat else None}

    by_kind = defaultdict(lambda: {"sessions": 0, "minutes": 0.0})
    for s in sessions:
        k = s["session"].split("_")[2]
        by_kind[k]["sessions"] += 1
        by_kind[k]["minutes"] += s["minutes"]
    summary = {
        "dataset": "DMD (Vicomtech), 2026 public RGB release, face camera; CC BY-NC-ND 4.0",
        "drivers": len({"_".join(s["session"].split("_")[:2]) for s in sessions}),
        "sessions": dict(by_kind),
        "per_frame": {k: total(k) for k in ("eyes", "eyes_rules", "road", "phone", "yawn")},
        "alerts": {k: events(f"{k}_events") for k in ("microsleep", "distraction", "phone")},
        "false_alerts": {k: sum(s["false_alerts"].get(k, 0) for s in sessions)
                         for k in sorted({k for s in sessions for k in s["false_alerts"]})},
        "eyes_unavailable_sessions": [s["session"] for s in sessions if s["eyes_available_rate"] < 0.9],
        "config": cfg.__dict__, "overrides": a.set or [], "only": a.only,
    }
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    cols = ["session", "minutes", "frames", "face_rate", "eyes_available_rate", "glasses_p_median",
            "sunglasses_p_median", "eyes_acc", "eyes_recall", "eyes_frames", "road_acc", "phone_recall", "microsleep_fired",
            "distraction_fired", "phone_fired", "false_alerts"]
    with open(f"{a.out}/sessions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for s in sessions:
            acc = lambda k: round(rates(*s[k])["accuracy"], 4) if k in s and sum(s[k]) else ""
            fired = lambda k: f"{sum(e['fired'] for e in s[k])}/{len(s[k])}"
            ph = rates(*s["phone"])["recall"] if sum(s["phone"]) else None
            w.writerow([s["session"], s["minutes"], s["frames"], round(s["face_rate"], 4),
                        round(s["eyes_available_rate"], 4), round(s["glasses_p_median"], 3),
                        round(s["sunglasses_p_median"], 3), acc("eyes"),
                        "" if not sum(s["eyes"]) or rates(*s["eyes"])["recall"] is None
                        else round(rates(*s["eyes"])["recall"], 4), sum(s["eyes"]), acc("road"),
                        "" if ph is None else round(ph, 4), fired("microsleep_events"),
                        fired("distraction_events"), fired("phone_events"),
                        json.dumps(s["false_alerts"])])
    print(json.dumps({k: summary[k] for k in ("drivers", "sessions", "alerts", "false_alerts")}, indent=1))
    for k, v in summary["per_frame"].items():
        if v:
            print(f"{k:10s} n={v['tp']+v['fp']+v['fn']+v['tn']:7d} acc {v['accuracy']:.3f} "
                  f"prec {v['precision'] and round(v['precision'], 3)} rec {v['recall'] and round(v['recall'], 3)}")


if __name__ == "__main__":
    main()
