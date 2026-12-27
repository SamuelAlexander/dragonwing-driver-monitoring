#!/usr/bin/env python3
"""Mark G3: does he look at his phone? For every frame of the glance, where each eye's line of sight meets the phone's screen: gaze.py OUT/world.json"""
import json, sys
d = json.load(open(sys.argv[1])); ev = {e["name"]: e["t"] for e in d["events"]}; W, H = .074 / 2 - .003, .155 / 2 - .004      # half the screen, inside its frame
G = [(f["t"], s, g) for f in d["frames"] if ev["head_down"] <= f["t"] <= ev["head_up"] for s, g in f["gaze"].items()]
on = [abs(g["x"]) <= W and abs(g["z"]) <= H for _, _, g in G]; face = max(g["facing"] for _, _, g in G)
print(f"{len(G) // 2} frames, {ev['head_down']} to {ev['head_up']} s: {sum(on)} of {len(on)} lines of sight land on the screen; at most {max(abs(g['x']) for _, _, g in G) * 1000:.0f} mm to the side (edge {W * 1000:.0f}) and {max(abs(g['z']) for _, _, g in G) * 1000:.0f} mm up or down (edge {H * 1000:.0f})")
print(f"the screen is at most {face:.0f} degrees off square to his line of sight; eyes turn {min(g['eye_down'] for _, _, g in G):.0f} to {max(g['eye_down'] for _, _, g in G):.0f} degrees down and {min(g['eye_left'] for _, _, g in G):.0f} to {max(g['eye_left'] for _, _, g in G):.0f} to his left")
ok = all(on) and face <= 30; print("G3 passes" if ok else "G3 FAILS"); sys.exit(not ok)
