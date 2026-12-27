#!/usr/bin/env python3
"""A 6 s clip -> what the app gets: 10 s and a bit of its own first second, forward and back, then the clip.   prepare.py CLIP.mp4 OUT.mp4 [seconds]

The app takes the first 10 s with a face as "looking at the road". The clip's event starts right away, so its calm first second has to stand in.
Prints where the clip starts in OUT. H.264, 8-bit 4:2:0, BT.709 tags for the board's decoder; the sound track and an extra last frame are cut.
"""
import subprocess, sys, cv2
src, out, calm = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
FF = "/opt/homebrew/bin/ffmpeg"; cap = cv2.VideoCapture(src); fps = round(cap.get(5)); F = []
while (r := cap.read())[0]: F.append(r[1])
F = F[:len(F) // fps * fps]; n = round(calm * fps); H, W = F[0].shape[:2]
loop = list(range(n)) + list(range(n - 2, 0, -1)); k = -(-round(10.5 * fps) // len(loop)); order = loop * k + list(range(len(F)))
p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709", "-c:v", "libx264", "-profile:v", "high", "-crf", "12", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for i in order: p.stdin.write(F[i].tobytes())
p.stdin.close(); assert p.wait() == 0
print(f"{out}: {len(order)} frames at {fps} fps, the clip starts at frame {len(loop) * k}, {len(loop) * k / fps:.3f} s")
