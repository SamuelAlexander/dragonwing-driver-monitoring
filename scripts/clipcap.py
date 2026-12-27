"""A cv2.VideoCapture that speaks the full video's frame numbers, for clips cut by dmd_cut.py.

A clip named like `gA_1_s5_0314T1426_f2041-2390_face.mp4` holds frames 2041 to 2390 of its
session's face video. Seeking to frame N and asking for the position use the session's frame
numbers, so a renderer can use the per-frame CSV's `frame` column unchanged. Any other file
opens with offset 0, exactly like cv2.VideoCapture.
"""
from __future__ import annotations

import os
import re

import cv2


class ClipCapture:
    def __init__(self, path: str):
        path = os.path.expanduser(path)
        self.cap = cv2.VideoCapture(path)
        m = re.search(r"_f(\d+)-(\d+)_[a-z]+\.\w+$", os.path.basename(path))
        self.offset = int(m[1]) if m else 0
        self.last = int(m[2]) if m else None

    def get(self, prop):
        v = self.cap.get(prop)
        return v + self.offset if prop == cv2.CAP_PROP_POS_FRAMES else v

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            value = max(0, value - self.offset)
        return self.cap.set(prop, value)

    def read(self):
        return self.cap.read()

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.cap.release()
