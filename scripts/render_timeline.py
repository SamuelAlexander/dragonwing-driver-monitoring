"""Timeline chart of what the driver-state rules saw and decided, for the README.

Replays a per-frame CSV (from `dms_frames.py` or `dms_app.py`) through `DriverMonitor` and
draws stacked rows on one time axis, each with its own limit from docs/thresholds.md:

  eye    face_attrib_net's eye-closed score, the 0.5 line, and shading where the rules
         counted the eyes as closed (after the median, the head-pitch gate, sunglasses)
  closed the eyes-closed timer against microsleep (1.5 s) and sleep (3.0 s)
  perclos share of the last minute with the eyes closed (shown, not alerted on)
  away   the head-away timer against long distraction (3.0 s)
  phone  seconds of phone in the last 30 s against 10 s

Every alert is a vertical line through all rows, labelled at the top.

    .venv/bin/python scripts/render_timeline.py results/eval/day_events_1_frames.csv \
        -o results/visuals/timeline-day-events.png --rows eye,closed,perclos,away
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from brandmark import mark_bgr, mark_file

import brand_tokens as T
from driver_state import DriverMonitor, LEVEL
from replay import parse_overrides, signals

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "assets", "fonts")
NAMES = {"distraction": "distraction", "microsleep": "microsleep", "sleep": "sleep",
         "unresponsive": "unresponsive", "phone": "phone", "eyes_unavailable": "eyes not visible"}


def hexc(c):
    return "#%02X%02X%02X" % c


def collect(frames_csv, cfg):
    m = DriverMonitor(cfg)
    rows = []
    for r in csv.DictReader(open(frames_csv)):
        st = m.update(signals(r))
        p = r.get("eye_closed_p")
        rows.append((st.t, float(p) if p not in ("", None) else np.nan, st.eyes_closed, st.closed_s,
                     np.nan if st.perclos is None else st.perclos, st.away_s, st.phone_s))
    return np.array(rows, dtype=float), m.events, m.cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--rows", default="eye,closed,perclos,away")
    ap.add_argument("--title", default="What the rules saw, and when they fired")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--set", nargs="*", help="override a Config field, e.g. calib_s=2")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    for w in ("SemiBold", "Bold", "ExtraBold"):
        font_manager.fontManager.addfont(os.path.join(FONTS, f"Montserrat-{w}.ttf"))
    plt.rcParams.update({"font.family": "Montserrat", "font.weight": "semibold"})

    d, events, cfg = collect(a.frames, parse_overrides(a.set))
    t = d[:, 0]
    sel = np.ones(len(t), bool)
    if a.start is not None:
        sel &= t >= a.start
    if a.end is not None:
        sel &= t <= a.end
    d, t = d[sel], t[sel]
    events = [e for e in events if t[0] <= e.t <= t[-1]]

    rows = a.rows.split(",")
    spec = {
        "eye": ("eye-closed score", 1, [(cfg.eye_closed_p, "closed above %.1f" % cfg.eye_closed_p)], (0, 1.02)),
        "closed": ("eyes closed (s)", 3, [(cfg.microsleep_s, "microsleep %.1f s" % cfg.microsleep_s),
                                          (cfg.sleep_s, "sleep %.1f s" % cfg.sleep_s)], None),
        "perclos": ("PERCLOS, last 60 s", 4, [], (0, None)),
        "away": ("head away (s)", 5, [(cfg.long_distraction_s, "distraction %.1f s" % cfg.long_distraction_s)], None),
        "phone": ("phone in last 30 s (s)", 6, [(cfg.phone_accum_s, "phone %.0f s" % cfg.phone_accum_s)], None),
    }
    fig, axes = plt.subplots(len(rows), 1, figsize=(14.4, 2.0 + 2.1 * len(rows)), dpi=100, sharex=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(hexc(T.BG))
    for ax, key in zip(axes, rows):
        label, col, limits, ylim = spec[key]
        y = d[:, col]
        ax.set_facecolor(hexc(T.PANEL))
        for s in ax.spines.values():
            s.set_color(hexc(T.LINE))
        ax.tick_params(colors=hexc(T.TEXT_2), labelsize=12)
        ax.grid(axis="y", color=hexc(T.LINE), lw=1)
        if key == "eye":
            closed = d[:, 2] > 0
            ax.fill_between(t, 0, 1.02, where=closed, color=hexc(T.CHIP), lw=0, step="mid")
        ax.plot(t, y, color=hexc(T.ACCENT_LINE), lw=2, drawstyle="steps-post" if key != "eye" else "default")
        top = np.nanmax(y) if np.isfinite(np.nanmax(y)) else 0
        for v, txt in limits:
            ax.axhline(v, color=hexc(T.WARN), lw=1.5, ls=(0, (6, 4)))
            ax.text(t[0] + 0.005 * (t[-1] - t[0]), v, " " + txt, color=hexc(T.TEXT_2), fontsize=11, va="bottom")
            top = max(top, v)
        ax.set_ylim(*(ylim if ylim and ylim[1] else ((ylim or (0,))[0], top * 1.25 + 1e-3)))
        if key == "perclos":
            from matplotlib.ticker import PercentFormatter
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel(label, color=hexc(T.TEXT_2), fontsize=12, rotation=0, ha="right", va="center")
        for e in events:
            ax.axvline(e.t, color=hexc(T.ALERT if LEVEL[e.kind] >= 2 else T.WARN), lw=1.5)
    for i, e in enumerate(events):
        axes[0].text(e.t, 1.04 + 0.16 * (i % 2), NAMES[e.kind], transform=axes[0].get_xaxis_transform(),
                     color=hexc(T.TEXT), fontsize=12, weight="bold", ha="center", va="bottom")
    axes[-1].set_xlabel("seconds", color=hexc(T.TEXT_2), fontsize=13)
    axes[-1].set_xlim(t[0], t[-1])
    fig.suptitle(a.title, color=hexc(T.TEXT), fontsize=24, weight="bold", y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.subplots_adjust(left=0.17)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, facecolor=fig.get_facecolor())
    mark_file(a.out)
    print(f"{a.out}: {len(t)} frames, {len(events)} alerts: " +
          ", ".join(f"{e.kind}@{e.t:.2f}" for e in events))


if __name__ == "__main__":
    main()
