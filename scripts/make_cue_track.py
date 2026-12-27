#!/usr/bin/env python3
"""Turn a take script (CSV) into a spoken cue track, so staged takes carry known event times.

For each row the track speaks the prompt, waits until the driver has looked at the road
for at least --lead seconds (Euro NCAP SD 202 starts every test 4.0 s before the event),
plays a high beep (do it now) and, after hold_s, a low beep (back to the road). The person
filming plays the track from a second device next to the camera, so the beeps are in the
recording's audio and find_cues.py can line the script up with the video.

Writes OUT (m4a) and OUT with .csv: the script with the scheduled beep times.
usage: make_cue_track.py takes/desk.csv out.m4a [--voice Samantha] [--lead 5]
Needs macOS `say` and ffmpeg.
"""
import argparse, csv, os, subprocess, tempfile

# arm64 Homebrew first: /usr/local (x86) comes first on PATH and hangs when Rosetta stalls.
_HB = "/opt/homebrew/bin"
FFMPEG = f"{_HB}/ffmpeg" if os.path.exists(f"{_HB}/ffmpeg") else "ffmpeg"
FFPROBE = f"{_HB}/ffprobe" if os.path.exists(f"{_HB}/ffprobe") else "ffprobe"

def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], check=True, capture_output=True, text=True)
    return float(out.stdout.strip())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script"); ap.add_argument("out")
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--lead", type=float, default=5.0,
                    help="seconds of looking at the road between the low beep and the next high beep")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.script)))
    tmp = tempfile.mkdtemp()
    hi, lo = os.path.join(tmp, "hi.wav"), os.path.join(tmp, "lo.wav")
    run([FFMPEG, "-y", "-f", "lavfi", "-i", "sine=frequency=1760:duration=0.25", "-ar", "48000", hi])
    run([FFMPEG, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", "-ar", "48000", lo])
    clips, sched = [], []
    t = 2.0  # time the previous event ended (driver back on the road)
    for i, r in enumerate(rows):
        hold = float(r["hold_s"])
        speech = os.path.join(tmp, f"s{i}.aiff")
        run(["say", "-v", a.voice, "-o", speech, r["prompt"]])
        d = duration(speech)
        t_speech = t + 0.6
        start = max(t + a.lead, t_speech + d + 1.0)
        clips.append((speech, t_speech))
        if r["kind"] == "end":
            sched.append({**r, "go_s": "", "back_s": ""})
            t = t_speech + d + 1.0
            break
        clips.append((hi, start))
        if hold > 0:
            clips.append((lo, start + hold))
        sched.append({**r, "go_s": f"{start:.2f}", "back_s": f"{start + hold:.2f}"})
        t = start + hold
    end = t + 1.0
    inputs, filters = [], []
    for k, (p, ts) in enumerate(clips):
        inputs += ["-i", p]
        filters.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(ts * 1000)}[a{k}]")
    mix = "".join(f"[a{k}]" for k in range(len(clips)))
    filters.append(f"{mix}amix=inputs={len(clips)}:normalize=0,apad,atrim=0:{end:.2f}[out]")
    run([FFMPEG, "-y", *inputs, "-filter_complex", ";".join(filters), "-map", "[out]",
         "-c:a", "aac", "-b:a", "128k", a.out])
    out_csv = os.path.splitext(a.out)[0] + ".csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sched[0].keys()))
        w.writeheader(); w.writerows(sched)
    print(f"{a.out}: {len(sched)} cues, {end:.0f} s; schedule in {out_csv}")

if __name__ == "__main__":
    main()
