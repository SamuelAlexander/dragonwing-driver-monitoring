#!/usr/bin/env python3
"""Two DMD figures the README quotes, from files that stay in ~/Datasets, as aggregates in results/.

  results/dmd/board_fps.csv
      one row per DMD video run on the board (from each session's *_run.txt): frames, seconds, FPS.
  results/dmd/ge28_false_distraction.csv
      gE-28 (parked, session s2): every distraction alert the evaluation calls false (DMD labels
      the gaze on the road), with the head's yaw from the calibrated neutral over the 3 s the
      rule timed before it (median and least) and at the alert frame, and the largest yaw in
      the window the failures video shows (12.6 to 21.6 s).
      Tuned values, as in the README.

    .venv/bin/python scripts/dmd_audit.py
"""
from __future__ import annotations

import csv, glob, os, re, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_state import DriverMonitor
from eval_dmd_all import DMD, labels_for, session
from replay import parse_overrides, signals

TUNED = ["eye_grace_s=0.2", "sunglasses_on_s=3.0", "eye_pitch_gate_up_deg=20"]
RUN = re.compile(r"(\d+) frames at \S+, pipeline ([\d.]+) s \(([\d.]+) FPS, NPU")
GE28, WINDOW = "gE_28_s2_0315T1012", (12.6, 21.6)


def board_fps(out="results/dmd/board_fps.csv"):
    rows = []
    for p in sorted(glob.glob(f"{DMD}/frames/*_run.txt")):
        m = RUN.search(open(p).read())
        if m:
            rows.append([os.path.basename(p)[:-8], int(m[1]), float(m[2]), float(m[3])])
    frames, secs = sum(r[1] for r in rows), sum(r[2] for r in rows)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "frames", "seconds", "fps"])
        w.writerows(rows)
        w.writerow(["all", frames, round(secs, 2), round(frames / secs, 1)])
    print(f"{out}: {len(rows)} runs, {frames} frames in {secs:.1f} s, {frames / secs:.1f} FPS overall")


def ge28(out="results/dmd/ge28_false_distraction.csv"):
    cfg = parse_overrides(TUNED)
    frames = f"{DMD}/frames/{GE28}_frames.csv"
    r = session(frames, labels_for(GE28), cfg)
    false_t = sorted(t for t, k in r["_false_at"] if k == "distraction")
    rows = list(csv.DictReader(open(frames)))
    m = DriverMonitor(cfg)
    dev = []          # (t, |yaw - neutral|, pitch - neutral) per frame with a face and a neutral
    for row in rows:
        m.update(signals(row))
        if m.neutral and row["face"] == "1" and row["yaw_deg"] and row["pitch_deg"]:
            dev.append((float(row["t_s"]), abs(float(row["yaw_deg"]) - m.neutral[1]),
                        float(row["pitch_deg"]) - m.neutral[0]))

    def at(t):
        return min(dev, key=lambda d: abs(d[0] - t))

    runup_s = cfg.long_distraction_s
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["what", "t_s", "runup_yaw_median_deg", "runup_yaw_min_deg", "alert_yaw_deg"])
        meds = []
        for t in false_t:
            ys = [d[1] for d in dev if t - runup_s <= d[0] <= t]
            meds.append(statistics.median(ys))
            w.writerow(["false_distraction_alert", round(t, 2), round(meds[-1], 1), round(min(ys), 1),
                        round(at(t)[1], 1)])
        w.writerow(["runup_median_range", "", f"{min(meds):.1f} to {max(meds):.1f}", "", ""])
        win = max((d for d in dev if WINDOW[0] <= d[0] <= WINDOW[1]), key=lambda d: d[1])
        w.writerow(["video_window_yaw_max", round(win[0], 2), "", "", round(win[1], 1)])
    print(f"{out}: {len(false_t)} false distraction alerts, run-up median yaw {min(meds):.1f} to "
          f"{max(meds):.1f} deg; video window max {win[1]:.1f} deg")


if __name__ == "__main__":
    board_fps()
    ge28()
