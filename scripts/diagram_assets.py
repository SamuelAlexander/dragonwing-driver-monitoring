#!/usr/bin/env python3
"""The photos in the how-it-works diagram (images/src/how-it-works*.html), cut from DMD clips
with the app's own replay (render_dmd_media.py's sessions, tuned thresholds):

  camera.jpg        the face camera's view, a clean frame of v4's driver before her closure
  screen.jpg        the same driver with the app's overlay while all is clear (azure face box)
  alert-*.jpg       a crop of each alert as it fires, the app's red box drawn (no chip: the
                    diagram's red card carries the word): microsleep (v4's moment), phone use
                    (v5's), and the first labelled distraction whose alert fired

They go into results/brand_frames/dmd (gitignored: raw DMD files never go into git);
the HTML reads them from there. It also checks that the limits typed in the diagrams match
driver_state.Config (the three timers and the phone window), so the diagram can't drift from the app.

    .venv/bin/python scripts/diagram_assets.py
"""
from __future__ import annotations

import os
import re
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_dmd_media as M      # noqa: E402

OUT = os.path.join(HERE, "..", "results", "brand_frames", "dmd")    # gitignored: DMD frames stay out of git
SRC = os.path.join(HERE, "..", "images", "src")


def frame_at(ses, t):
    i = min(range(len(ses.rows)), key=lambda k: abs(ses.t[k] - t))
    n = int(ses.rows[i]["frame"])
    p = M.find_clip(ses.stem, "face", n, n)
    if p is None:
        raise SystemExit(f"{ses.stem}: no face clip holds frame {n}")
    return i, M.Reader(p).at(n)


def shot(ses, t, size, pad, name, overlay=True, labels=False, s=0.9):
    i, f = frame_at(ses, t)
    k = ses.idx(t - 1.0, t + 1.0)
    rect = M.rect_for(M.face_boxes([ses.rows[j] for j in k]), size[0] / size[1], f.shape[1], f.shape[0], pad=pad)
    img = (M.hud_tile(f, ses.rows[i], ses.states[i], ses.cfg, rect, size, M.TileLook(s, labels=labels))
           if overlay else M.crop_to(f, rect, size))
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    st = ses.states[i]
    print(f"{name}: {ses.stem} t={ses.t[i]:.2f} s alerts={st.alerts} away={st.away_s:.1f} closed={st.closed_s:.1f} phone={st.phone_s:.1f}")


def distraction():
    for m in M.moments("away"):          # labelled glances away from the road
        if m["tuned"] != "True" or not m["latency"]:
            continue
        ses = M.Session.get(m["session"])
        t0 = float(m["t0"])
        ta = ses.event("distraction", t0, t0 + float(m["dur"]) + 1.0)
        if ta is None or not M.window_ok(ses, ta - 1.0, ta + 1.0):
            continue
        if any(abs(e.t - ta) < 3 and e.kind != "distraction" for e in ses.events):
            continue
        return ses, ta
    raise SystemExit("no labelled distraction with a fired alert and a clip")


def main():
    os.makedirs(OUT, exist_ok=True)
    stem, t0, t1, tc, ta = M.closure_pick(0, pre=4.0, post=2.5)[:5]        # v4's microsleep
    ses = M.Session.get(stem)
    shot(ses, tc - 2.0, (400, 520), 1.3, "camera.jpg", overlay=False)
    shot(ses, tc - 2.0, (640, 480), 1.3, "screen.jpg", s=0.8)
    shot(ses, ta + 0.2, (240, 172), 0.2, "alert-microsleep.jpg", s=0.8)
    cands = M.pick_phone(("face", "body"))                                   # v5's phone call
    v1_driver = M.driver(M.pick_phone(("face",), pre=12.0, post=3.0)[0][0])
    pstem, p0, p1, _ = next((c for c in cands if M.driver(c[0]) != v1_driver), cands[0])
    pses = M.Session.get(pstem)
    shot(pses, pses.event("phone", p0, p1) + 0.2, (240, 172), 0.45, "alert-phone.jpg", s=0.8)
    dses, td = distraction()
    shot(dses, td + 0.2, (240, 172), 0.2, "alert-distraction.jpg", s=0.8)

    c = ses.cfg
    want = {"a-away": f"{c.long_distraction_s:.1f} s", "a-closed": f"{c.microsleep_s:.1f} s",
            "a-phone": f"{c.phone_accum_s:.0f} s"}
    for f in ("how-it-works.html", "how-it-works-phone.html"):
        html = open(os.path.join(SRC, f)).read()
        for cid, v in want.items():
            m = re.search(rf'id="{cid}".*?<div class="t">([^<]+)</div>', html, re.S)
            if not m or m[1].strip() != v:
                raise SystemExit(f"{f}: {cid} shows {m[1] if m else 'nothing'}, the app's limit is {v}")
        win = f"{c.phone_window_s:.0f} s"
        m = re.search(r'id="a-phone".*?<div class="what">([^<]+)</div>', html, re.S)
        if not m or not m[1].strip().endswith(win):
            raise SystemExit(f"{f}: a-phone's window reads {m[1] if m else 'nothing'}, the app's is {win}")
    print("diagram limits match driver_state.Config:", want, "phone window", f"{c.phone_window_s:.0f} s")


if __name__ == "__main__":
    main()
