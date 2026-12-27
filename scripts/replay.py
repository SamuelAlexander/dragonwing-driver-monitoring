#!/usr/bin/env python3
"""Run the driver-state rules over a per-frame CSV from dms_frames.py.

Writes the alerts as JSON lines and prints them. With --timeline, also writes a
per-frame state CSV (for plots and for checking a take by eye).

usage: replay.py FRAMES.csv EVENTS.jsonl [--timeline OUT.csv] [--set key=value ...]
"""
from __future__ import annotations

import argparse, csv, dataclasses, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_state import Config, DriverMonitor, Signals


def f(v):
    return float(v) if v not in ("", None) else None


def signals(row) -> Signals:
    return Signals(t=float(row["t_s"]), face=row["face"] == "1", pitch=f(row.get("pitch_deg")),
                   yaw=f(row.get("yaw_deg")), eye_closed_p=f(row.get("eye_closed_p")),
                   sunglasses_p=f(row.get("sunglasses_p")), phone_conf=f(row.get("phone_conf")))


def replay(frames_csv: str, cfg: Config, timeline: str | None = None):
    m = DriverMonitor(cfg)
    out = None
    if timeline:
        out = csv.writer(open(timeline, "w", newline=""))
        out.writerow(["t_s", "calibrated", "off_road", "eyes_closed", "eyes_available", "phone",
                      "away_s", "closed_s", "phone_s", "level", "alerts", "perclos"])
    for row in csv.DictReader(open(frames_csv)):
        st = m.update(signals(row))
        if out:
            out.writerow([st.t, int(st.calibrated), int(st.off_road), int(st.eyes_closed),
                          int(st.eyes_available), int(st.phone), round(st.away_s, 3),
                          round(st.closed_s, 3), round(st.phone_s, 3), st.level, "|".join(st.alerts),
                          "" if st.perclos is None else round(st.perclos, 4)])
    return m


def parse_overrides(items):
    cfg = Config()
    for it in items or []:
        k, v = it.split("=", 1)
        setattr(cfg, k, type(getattr(cfg, k))(v))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("events")
    ap.add_argument("--timeline")
    ap.add_argument("--set", nargs="*", help="override a Config field, e.g. yaw_cone_deg=30")
    a = ap.parse_args()
    cfg = parse_overrides(a.set)
    m = replay(a.frames, cfg, a.timeline)
    with open(a.events, "w") as fh:
        for e in m.events:
            fh.write(json.dumps(dataclasses.asdict(e)) + "\n")
    print(f"neutral pose (pitch, yaw): {tuple(round(v, 1) for v in m.neutral) if m.neutral else None}")
    for e in m.events:
        print(f"{e.t:8.2f} s  {e.kind}")
    print(f"{len(m.events)} alerts -> {a.events}")


if __name__ == "__main__":
    main()
