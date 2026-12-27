"""Pick the DMD moments worth showing, and the clip segments to cut for them.

Runs the same evaluation as eval_dmd_all.py, once with the shipped thresholds and once with
the tuned ones, and lists for every session:
  closure      each labelled eye closure of 1.5 s or more, with whether microsleep fired
  yawn         labelled yawns (up to 2 per session)
  phone        each phonecall/texting action, with whether the phone alert fired
  away         each not_looking_road stretch of 3 s or more (up to 3), distraction fired or not
  false        every alert with no matching label nearby
  glasses      eyes_unavailable notices (the sunglasses score firing on ordinary glasses)
  normal       one quiet stretch per session (safe driving, or the start of a drowsiness session)
Each moment gets a clip window (4 s before, 3 s after), windows in a session are merged into
segments, and segments are written as face-video frame ranges for dmd_cut.sh.

    .venv/bin/python scripts/dmd_moments.py          # -> ~/Datasets/driver-monitoring/dmd/moments.csv, segments.csv
"""
from __future__ import annotations

import csv
import glob
import json
import os

from driver_state import Config
from eval_dmd_all import DMD, labels_for, session
from replay import parse_overrides

TUNED = ["eye_grace_s=0.2", "sunglasses_on_s=3.0", "eye_pitch_gate_up_deg=20"]
PRE, POST = 4.0, 3.0


def moments(stem: str, shipped: dict, tuned: dict) -> list[dict]:
    out = []
    add = lambda kind, t0, dur, **kw: out.append({"session": stem, "kind": kind, "t0": round(t0, 2),
                                                  "dur": round(dur, 2), **kw})
    for e, f in zip(shipped["microsleep_events"], tuned["microsleep_events"]):
        add("closure", e["start_s"], e["dur_s"], shipped=e["fired"], tuned=f["fired"],
            latency=f["latency_s"])
    for t0, d in shipped["_yawns"][:2]:
        add("yawn", t0, d)
    phone = {(e["start_s"]): e for e in tuned["phone_events"]}
    for typ, t0, d in sorted(shipped["_actions"], key=lambda x: x[1]):
        name = typ.split("/")[-1]
        if name.startswith(("phonecall", "texting")):
            e = phone.get(t0)
            add("phone", t0, min(d, 16.0), action=name, tuned=None if e is None else e["fired"],
                latency=None if e is None else e["latency_s"])
    for e in sorted(tuned["distraction_events"], key=lambda e: -e["dur_s"])[:3]:
        add("away", e["start_s"], min(e["dur_s"], 8.0), tuned=e["fired"], latency=e["latency_s"])
    seen = set()             # false alerts: up to 3 per session, the same alert once for both configs
    for cfg_name, r in (("shipped", shipped), ("tuned", tuned)):
        for t, k in r["_false_at"]:
            if (round(t), k) not in seen and len(seen) < 3:
                seen.add((round(t), k))
                add("false", t - 2.0, 2.5, alert=k, config=cfg_name)
    glasses = [t for t, k in shipped["_fired"] if k == "eyes_unavailable"][:2]
    for t in glasses:
        add("glasses", t - 1.0, 3.0)
    safe = [(t0, d) for typ, t0, d in shipped["_actions"] if typ.endswith("safe_drive") and d >= 12]
    if safe:
        t0, d = max(safe, key=lambda x: x[1])
        add("normal", t0 + 1.0, 10.0)
    elif stem.split("_")[2] == "s5":
        add("normal", 12.0, 10.0)
    return out


def main():
    rows, segs = [], []
    for f in sorted(glob.glob(f"{DMD}/frames/*_frames.csv")):
        stem = os.path.basename(f).replace("_frames.csv", "")
        labels = labels_for(stem)
        if not labels:
            continue
        cache = f"{DMD}/moments_cache/{stem}.json"     # per session, valid while the CSV is unchanged
        if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(f):
            c = json.load(open(cache))
            ms, fps, nframes = c["moments"], c["fps"], c["frames"]
        else:
            shipped = session(f, labels, Config())
            tuned = session(f, labels, parse_overrides(TUNED))
            ms, fps, nframes = moments(stem, shipped, tuned), shipped["fps"], shipped["frames"]
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            json.dump({"moments": ms, "fps": fps, "frames": nframes}, open(cache, "w"))
        rows += ms
        win = sorted((max(0.0, m["t0"] - PRE), m["t0"] + m["dur"] + POST) for m in ms)
        merged: list[list[float]] = []
        for a, b in win:
            if merged and a <= merged[-1][1] + 1.0:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:   # t_s is the frame's media time; frame ~ t * fps (first pts ~0.07 s)
            segs.append({"session": stem, "start_s": round(a, 2), "end_s": round(b, 2),
                         "frame_a": int(a * fps), "frame_b": min(nframes - 1, int(b * fps) + 1),
                         "kinds": "|".join(sorted({m["kind"] for m in ms
                                                   if m["t0"] < b and m["t0"] + m["dur"] > a}))})
        print(f"{stem}: {len(ms)} moments, {len(merged)} segments, "
              f"{sum(b - a for a, b in merged):.0f} s")
    keys = ["session", "kind", "t0", "dur", "shipped", "tuned", "latency", "action", "alert", "config"]
    with open(f"{DMD}/moments.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    with open(f"{DMD}/segments.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(segs[0])); w.writeheader(); w.writerows(segs)
    print(f"{len(rows)} moments, {len(segs)} segments, {sum(s['end_s'] - s['start_s'] for s in segs) / 60:.1f} min")


if __name__ == "__main__":
    main()
