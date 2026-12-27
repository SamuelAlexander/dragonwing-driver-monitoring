"""How far the inside of the car moves in a clip (mark M6): steady.py CLIP.mp4 x0,y0,x1,y1 ...     Patches of the car's inside, never the driver, the wheel or a window.
Each patch is compared with itself in frame 0 (phase correlation), every 6th frame. A match under 0.3 is not trusted, and says so."""
import sys, cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1]); F = []
while (r := cap.read())[0]: F.append(cv2.cvtColor(r[1], cv2.COLOR_BGR2GRAY))
for q in sys.argv[2:]:
    x0, y0, x1, y1 = (int(v) for v in q.split(",")); a = np.float32(F[0][y0:y1, x0:x1]); w = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    s = [cv2.phaseCorrelate(a, np.float32(f[y0:y1, x0:x1]), w) for f in F[6:144:6]]; print(f"{q}: {max(np.hypot(*d) for d, _ in s):.2f} px at worst, weakest match {min(c for _, c in s):.2f}" + (" (not trusted)" if min(c for _, c in s) < .3 else ""))
