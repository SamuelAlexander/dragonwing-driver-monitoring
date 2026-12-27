#!/usr/bin/env python3
"""Find the cue track's beeps in a recording and write the take's event times in video time.

The cue track (make_cue_track.py) plays a 1760 Hz beep when an event starts and a 440 Hz
beep when it ends. This script measures both tones in the recording's audio in 10 ms
steps, matches the detected high beeps to the schedule with one constant offset, and
writes labels: event id, kind, expected alert, and cue, start and back times in seconds
of video.
These are cue times; the hand-labelled event start (first frame of movement, SD 202 1.1)
comes a reaction time later and is refined from frames.

usage: find_cues.py VIDEO SCHEDULE.csv OUT.csv
"""
import csv, os, subprocess, sys
import numpy as np

# arm64 Homebrew first: /usr/local (x86) comes first on PATH and hangs when Rosetta stalls.
_HB = "/opt/homebrew/bin"
FFMPEG = f"{_HB}/ffmpeg" if os.path.exists(f"{_HB}/ffmpeg") else "ffmpeg"
FFPROBE = f"{_HB}/ffprobe" if os.path.exists(f"{_HB}/ffprobe") else "ffprobe"

SR, HOP, WIN = 16000, 160, 640  # 10 ms hop, 40 ms window

def audio(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768

def tone_onsets(x, freq, min_gap=0.8):
    n = (len(x) - WIN) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n] * np.hanning(WIN)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    bins = np.fft.rfftfreq(WIN, 1 / SR)
    power = spec ** 2
    band = power[:, np.abs(bins - freq) <= 60].sum(axis=1)
    total = power[:, (bins > 100) & (bins < 4000)].sum(axis=1) + 1e-12
    score = band / total  # a pure tone puts most of the energy in its own bins
    on = (score > 0.3) & (band > 8 * np.median(band))
    onsets, last = [], -1e9
    for i in np.flatnonzero(on):
        t = i * HOP / SR
        if t - last > min_gap:
            onsets.append(t)
        last = t
    return onsets

def main():
    video, sched_path, out = sys.argv[1:4]
    sched = [r for r in csv.DictReader(open(sched_path)) if r["go_s"]]
    x = audio(video)
    hi = tone_onsets(x, 1760)
    if not hi:
        sys.exit("no cue beeps found")
    go = np.array([float(r["go_s"]) for r in sched])
    # try every pairing of a detected beep with a scheduled one; keep the offset most beeps agree on
    def agree(off):
        return int(np.sum(np.min(np.abs(np.subtract.outer(go + off, hi)), axis=1) < 0.15))
    best = max(((h - g, agree(h - g)) for h in hi for g in go), key=lambda p: p[1])
    offset, matched = best
    if matched < max(3, len(sched) // 2):
        sys.exit(f"only {matched} of {len(sched)} beeps line up with the schedule: play the cue track louder")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        # start_s starts as the cue time; labelling replaces it with the first frame of the
        # movement and sets refined=1 (evaluate.py reads start_s and back_s)
        w.writerow(["id", "kind", "expect", "cue_go_s", "start_s", "back_s", "refined"])
        for r in sched:
            go, back = float(r["go_s"]) + offset, float(r["back_s"]) + offset
            w.writerow([r["id"], r["kind"], r["expect"], f"{go:.2f}", f"{go:.2f}", f"{back:.2f}", 0])
    print(f"{video}: offset {offset:+.2f} s, {matched}/{len(sched)} scheduled beeps matched "
          f"({len(hi)} high beeps detected)")
    if matched < len(sched):
        print("warning: some beeps were not heard; check those events by eye", file=sys.stderr)

if __name__ == "__main__":
    main()
