"""Cut the media segments (dmd_moments.py's segments.csv) out of DMD archives.

For each session in an archive that has segments, the face video is pulled to a temporary
file and each segment cut by exact frame range (ffmpeg trim, so frame N of the clip is face
frame frame_a + N, matching the per-frame CSV). Phone and look-away segments also get the
body camera, shifted by DMD's sync frame_shift from the label file; the session's first
"normal" segment also gets the three-camera mosaic. Clips are 4:2:0 H.264 CRF 22 at the
source 1280x720, in ~/Datasets/driver-monitoring/dmd/media_src/. The archive is only read.

    .venv/bin/python scripts/dmd_cut.py ~/Datasets/driver-monitoring/dmd/distraction/*.tar.gz
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

from eval_dmd_all import dmd_stem, labels_for

DMD = os.path.expanduser("~/Datasets/driver-monitoring/dmd")
OUT = f"{DMD}/media_src"
FFMPEG = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg"


def members(archive: str) -> list[str]:
    r = subprocess.run(["tar", "-tzf", archive], capture_output=True, text=True)
    return [m for m in r.stdout.splitlines() if m.endswith((".mp4", ".avi"))]


def shift_of(stem: str, cam: str) -> int:
    for p in labels_for(stem):
        streams = json.load(open(p))["openlabel"]["streams"]
        return int(streams.get(f"{cam}_camera", {}).get("stream_properties", {})
                   .get("sync", {}).get("frame_shift", 0))
    return 0


def cut(src: str, ranges: list[tuple[int, int]], dsts: list[str]):
    """All segments of one video in one decode pass: split, then one trim per segment."""
    n = len(ranges)
    graph = f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n)) + ";" + ";".join(
        f"[s{i}]trim=start_frame={a}:end_frame={b + 1},setpts=PTS-STARTPTS[o{i}]"
        for i, (a, b) in enumerate(ranges))
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-y", "-i", src, "-filter_complex", graph]
    for i, d in enumerate(dsts):
        cmd += ["-map", f"[o{i}]", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "fast",
                "-crf", "22", "-pix_fmt", "yuv420p", "-an", d]
    subprocess.run(cmd, check=True)


def main():
    segs = list(csv.DictReader(open(f"{DMD}/segments.csv")))
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="dmdcut", dir=os.environ.get("TMPDIR"))
    try:
        for archive in sys.argv[1:]:
            ms = members(archive)
            for stem in sorted({s["session"] for s in segs}):
                mine = [s for s in segs if s["session"] == stem]
                for cam in ("face", "body", "mosaic"):
                    want = [s for s in mine if cam == "face"
                            or (cam == "body" and ("phone" in s["kinds"] or "away" in s["kinds"]))
                            or (cam == "mosaic" and "normal" in s["kinds"])][: (1 if cam == "mosaic" else None)]
                    src = [m for m in ms if dmd_stem(m) == stem and f"_rgb_{cam}." in m]
                    todo = [s for s in want if not os.path.exists(
                        f"{OUT}/{stem}_f{s['frame_a']}-{s['frame_b']}_{cam}.mp4")]
                    if not src or not todo:
                        continue
                    subprocess.run(["tar", "-xzf", archive, "-C", tmp, src[0]], capture_output=True)
                    path = f"{tmp}/{src[0]}"
                    if not os.path.exists(path):
                        print(f"{stem} {cam}: not in this download, skipped"); continue
                    sh = shift_of(stem, cam) if cam == "body" else 0
                    ranges = [(max(0, int(s["frame_a"]) + sh), int(s["frame_b"]) + sh) for s in todo]
                    dsts = [f"{OUT}/{stem}_f{s['frame_a']}-{s['frame_b']}_{cam}.mp4" for s in todo]
                    try:
                        cut(path, ranges, dsts)
                        for d in dsts:
                            print(f"{os.path.basename(d)}  {os.path.getsize(d) / 1e6:.1f} MB", flush=True)
                    except subprocess.CalledProcessError:
                        print(f"{stem} {cam}: FAILED (truncated source?)", flush=True)
                        for d in dsts:
                            if os.path.exists(d):
                                os.remove(d)
                    os.remove(path)
            print(f"## done {os.path.basename(archive)}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
