"""Charts of the DMD evaluation for the README, from results/dmd/ only.

  dmd-eyes-per-driver.png   face_attrib_net per frame, one row per drowsiness session: accuracy
                            and recall of closed eyes against DMD's labels (the spread, not a mean)
  dmd-alerts.png            share of DMD's labeled events that fired the matching alert, held-out
                            drivers, shipped and tuned thresholds
  dmd-pitch-gate.png        the head-pitch gate trade-off: microsleep recall against false
                            microsleeps per hour where nobody acts drowsy

    .venv/bin/python scripts/render_dmd_charts.py     # -> results/visuals/dmd-*.png
"""
from __future__ import annotations

import csv
import json
import os

from brand_v4 import ACCENT, HAZE, LINE, TEXT, axis_name, brand_chart, hexc, tick_size

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "dmd")
OUT = os.path.join(HERE, "..", "results", "visuals")
FOOT = ["Data: Driver Monitoring Dataset (DMD), Vicomtech", "dmd.vicomtech.org"]


def legend(ax, loc):
    leg = ax.legend(loc=loc, frameon=False, fontsize=tick_size(), handletextpad=0.6)
    for t, h in zip(leg.get_texts(), leg.legend_handles):
        t.set_color(hexc(TEXT))
    return leg


def eyes_per_driver():
    rows = []
    for split in ("dev", "tuned"):
        p = os.path.join(RES, split, "sessions.csv")
        for r in csv.DictReader(open(p)):
            if r["session"].split("_")[2] == "s5" and r["eyes_recall"]:
                rows.append((r["session"], split, float(r["eyes_acc"]), float(r["eyes_recall"]),
                             int(r["eyes_frames"])))
    rows.sort(key=lambda x: x[3])
    takes = {}                                    # drivers recorded twice: "take 1" and "take 2" by time
    for s in sorted(r[0] for r in rows):
        takes.setdefault(s.rsplit("_", 1)[0], []).append(s)

    def name(s, sp):
        d = takes[s.rsplit("_", 1)[0]]
        take = f", take {d.index(s) + 1}" if len(d) > 1 else ""
        return f"{'-'.join(s.split('_')[:2])}{take}{' (dev)' if sp == 'dev' else ''}"

    def plot(fig, ax):
        ys = range(len(rows))
        for y, (s, split, acc, rec, n) in zip(ys, rows):
            ax.plot([rec, acc], [y, y], color=hexc(HAZE), lw=2, zorder=1)
        ax.scatter([r[2] for r in rows], ys, s=110, color=hexc(TEXT), zorder=2, label="accuracy, all frames")
        ax.scatter([r[3] for r in rows], ys, s=110, color=hexc(ACCENT), zorder=3, label="recall of closed eyes")
        ax.set_yticks(list(ys))
        ax.set_yticklabels([name(s, sp) for s, sp, *_ in rows])
        lo = min(r[3] for r in rows)
        ax.set_xlim(min(0.5, lo - 0.05), 1.01)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.grid(axis="x", color=hexc(LINE), lw=1)
        ax.grid(axis="y", visible=False)
        axis_name(ax, "share of frames", "x")
        legend(ax, "upper left")

    n = sum(r[4] for r in rows)
    drivers = len({tuple(r[0].split("_")[:2]) for r in rows})
    brand_chart(os.path.join(OUT, "dmd-eyes-per-driver.png"), "Eye state per drowsiness session",
                f"face_attrib_net on the NPU against DMD's labels: {drivers} drivers, {n:,} labeled frames",
                FOOT, plot, size=(1600, 1200), left=250, bottom_pad=120, grid=None)


def alerts():
    s = {k: json.load(open(os.path.join(RES, k, "summary.json"))) for k in ("shipped", "tuned")}
    kinds = [("microsleep", "Microsleep\neyes closed 1.5 s"), ("distraction", "Distraction\nhead away 3 s"),
             ("phone", "Phone use\n10 s in 30 s")]

    def plot(fig, ax):
        h = 0.22                          # under 5 % of the height: a bar, not a copper block
        for i, (k, label) in enumerate(kinds):
            for j, (cfg, col) in enumerate((("shipped", TEXT), ("tuned", ACCENT))):
                a = s[cfg]["alerts"][k]
                share = a["fired"] / a["events"] if a["events"] else 0
                y = i + (j - 0.5) * h * 1.2
                ax.barh(y, share, height=h, color=hexc(col), label=f"{cfg} thresholds" if i == 0 else None)
                ax.text(share + 0.012, y, f"{a['fired']} of {a['events']}", color=hexc(col),
                        fontsize=tick_size(), va="center", weight="bold")
        ax.set_yticks(range(len(kinds)))
        ax.set_yticklabels([k[1] for k in kinds], color=hexc(TEXT))
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", color=hexc(LINE), lw=1)
        ax.grid(axis="y", visible=False)
        legend(ax, "lower right")

    d = s["tuned"]
    brand_chart(os.path.join(OUT, "dmd-alerts.png"), "Which labeled events fired their alert",
                f"Held-out DMD drivers ({d['drivers']}), events long enough to reach each threshold",
                FOOT, plot, left=270, bottom_pad=70, right=60, grid=None)


def pitch_gate():
    rows = list(csv.DictReader(open(os.path.join(RES, "pitch_sweep.csv"))))
    x = [float(r["false_per_hour"]) for r in rows]
    y = [float(r["recall"]) for r in rows]

    def plot(fig, ax):
        ax.plot(x, y, color=hexc(ACCENT), lw=3, zorder=1)
        points = {}                               # gates that land on the same point share a label
        for r, xi, yi in zip(rows, x, y):
            points.setdefault((xi, yi), []).append(r["pitch_gate_deg"])
        for (xi, yi), gates in points.items():
            default = "8" in gates
            ax.scatter([xi], [yi], s=200 if default else 110, zorder=2, marker="s",
                       color=hexc(TEXT if default else ACCENT))
            ax.annotate(" and ".join(g + "°" for g in gates) + ("  (the app's limit)" if default else ""), (xi, yi),
                        xytext=(12, -30), textcoords="offset points", color=hexc(TEXT), fontsize=tick_size(),
                        weight="bold" if default else "semibold")
        axis_name(ax, "false microsleep alerts per hour, sessions where nobody acts drowsy", "x")
        axis_name(ax, "microsleeps caught", "y")
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, max(x) * 1.18)
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(color=hexc(LINE), lw=1)

    brand_chart(os.path.join(OUT, "dmd-pitch-gate.png"), "How far down may the head go?",
                "Closed eyes count only with the head at most this far below neutral. Held-out drivers, tuned rules",
                FOOT, plot, left=150, bottom_pad=120)


def main():
    eyes_per_driver()
    alerts()
    pitch_gate()


if __name__ == "__main__":
    main()
