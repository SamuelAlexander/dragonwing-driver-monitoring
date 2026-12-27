#!/usr/bin/env python3
"""Score a take: did the right alert fire, how late, and what fired that shouldn't have.

Inputs: the take's labels (CSV with id, kind, expect, start_s, back_s: start_s is the
hand-labelled first frame of the event, SD 202 1.1's T_away or T_close) and the alerts
from replay.py (JSON lines). Pass rule, copied from SD 202 4.1: an alert fires no later
than its threshold + 0.2 s after the event start (phone use: within +-2.0 s of 10 s).
Every alert that falls outside a labelled event is a false alert.

usage: evaluate.py LABELS.csv EVENTS.jsonl OUT.csv
"""
from __future__ import annotations

import csv, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_state import Config

C = Config()
# what each labelled behaviour must raise, with the expected latency and the tolerance after it
REQUIRED = {
    "microsleep": [("microsleep", C.microsleep_s, 0.2)],
    "sleep+unresponsive": [("microsleep", C.microsleep_s, 0.2), ("sleep", C.sleep_s, 0.2),
                           ("unresponsive", C.unresponsive_eyes_s, 0.2)],
    "long_distraction": [("distraction", C.long_distraction_s, 0.2)],
    "phone": [("phone", C.phone_accum_s, 2.0)],
    "eyes_unavailable": [("eyes_unavailable", 0.0, 10.0)],   # DE 1.1.1.2: inform within 10 s
}
# alerts a labelled event may also raise without counting as false (e.g. a long glance away
# that lasts past distraction + 3 s escalates to unresponsive, as DE 1.3.5 says it should)
ALLOWED_EXTRA = {"long_distraction": {"unresponsive"}, "phone": {"distraction"},
                 "eyes_unavailable": set()}


def main():
    labels_csv, events_jsonl, out_csv = sys.argv[1:4]
    labels = [r for r in csv.DictReader(open(labels_csv)) if r.get("start_s")]
    events = [json.loads(l) for l in open(events_jsonl)]
    used = set()
    rows = []
    for lab in labels:
        start, back = float(lab["start_s"]), float(lab["back_s"] or lab["start_s"])
        expect = lab["expect"]
        for kind, thr, tol in REQUIRED.get(expect, []):
            hit = next((i for i, e in enumerate(events) if e["kind"] == kind and i not in used
                        and start - 0.5 <= e["t"] <= start + thr + tol + 1.0), None)
            lat = events[hit]["t"] - start if hit is not None else None
            if hit is not None:
                used.add(hit)
            if kind == "phone":
                ok = lat is not None and abs(lat - thr) <= tol
            else:
                ok = lat is not None and lat <= thr + tol
            rows.append({"id": lab["id"], "behaviour": lab["kind"], "alert": kind,
                         "start_s": f"{start:.2f}", "fired_s": f"{events[hit]['t']:.2f}" if hit is not None else "",
                         "latency_s": f"{lat:.2f}" if lat is not None else "", "threshold_s": thr,
                         "result": "pass" if ok else ("late" if lat is not None else "miss")})
        # extras inside the event window are explained, not false
        for i, e in enumerate(events):
            if i not in used and start - 0.5 <= e["t"] <= back + 1.5 and \
                    e["kind"] in ALLOWED_EXTRA.get(expect, set()):
                used.add(i)
    for i, e in enumerate(events):
        if i not in used:
            near = min(labels, key=lambda l: abs(float(l["start_s"]) - e["t"]), default=None)
            rows.append({"id": "", "behaviour": "", "alert": e["kind"], "start_s": "",
                         "fired_s": f"{e['t']:.2f}", "latency_s": "", "threshold_s": "",
                         "result": f"false (nearest label {near['id']})" if near else "false"})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader(); w.writerows(rows)
    n_req = sum(1 for r in rows if r["id"])
    n_pass = sum(1 for r in rows if r["result"] == "pass")
    n_false = sum(1 for r in rows if r["result"].startswith("false"))
    for r in rows:
        print(f"{r['id']:>10} {r['alert']:>16} start {r['start_s']:>7} fired {r['fired_s']:>7} "
              f"latency {r['latency_s']:>5}  {r['result']}")
    print(f"{n_pass}/{n_req} required alerts on time, {n_false} false alerts -> {out_csv}")


if __name__ == "__main__":
    main()
