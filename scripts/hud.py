"""Overlay for the driver monitor: a transparent BGRA layer drawn per frame.

The video never passes through here. On the board qtivcomposer blends this layer over
the frame on the GPU; `blend()` does the same on the CPU for stills. Colours and fonts
come from the brand tokens (brand_tokens.py, brand v4): the face box azure while all is clear,
amber while a timer counts, red on a face alert (the phone box turns red on phone use); labels and panels on opaque ink plates.

Layout at 1080p:
  top left   title, the driver state in its colour, and three timers with bars that
             fill towards their Euro NCAP threshold: head away, eyes closed, phone
  top right  board, runtime and the media clock
  bottom     the alert banner: a solid red chip with a bright red frame; unresponsive pulses
  on video   the face box (blue, amber while a timer counts, red on a face alert), the eye
             landmarks, the phone box (amber, red on phone use)
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np

import brand_tokens as T

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONTS = {"bold": "Montserrat-Bold.ttf", "semi": "Montserrat-SemiBold.ttf",
         "xbold": "Montserrat-ExtraBold.ttf"}
WHITE = T.TEXT                # bone
INK = T.INK

BANNER = {
    "unresponsive": "Driver unresponsive",
    "sleep": "Sleep: wake up",
    "microsleep": "Microsleep",
    "distraction": "Eyes on the road",
    "phone": "Phone use",
}
STATUS = {"unresponsive": "Unresponsive", "sleep": "Asleep", "microsleep": "Microsleep",
          "distraction": "Distracted", "phone": "Phone use"}


def _bgra(rgb, a: float = 1.0):
    r, g, b = rgb
    return (b, g, r, int(255 * a))


class _Text:
    """TrueType text with OpenCV's FreeType module (in the container) or Pillow."""

    def __init__(self, path: str):
        self.ft = None
        if hasattr(cv2, "freetype"):
            self.ft = cv2.freetype.createFreeType2()
            self.ft.loadFontData(path, 0)
        else:
            from PIL import ImageFont
            self.path, self.ImageFont, self.cache = path, ImageFont, {}

    def _pil(self, size):
        if size not in self.cache:
            self.cache[size] = self.ImageFont.truetype(self.path, size)
        return self.cache[size]

    def width(self, text, size):
        if self.ft:
            return self.ft.getTextSize(text, size, -1)[0][0]
        return int(self._pil(size).getlength(text))

    def cap(self, size):
        if self.ft:
            return self.ft.getTextSize("H", size, -1)[0][1]
        b = self._pil(size).getbbox("H")
        return b[3] - b[1]

    def put(self, img, text, x, base, size, rgb):
        """Draw onto an opaque area of the layer, baseline at `base`."""
        if self.ft:
            self.ft.putText(img, text, (int(x), int(base)), size, _bgra(rgb), -1, cv2.LINE_AA, True)
            return
        from PIL import Image, ImageDraw
        font = self._pil(size)
        l, t, r, b = font.getbbox(text, anchor="ls")
        x0, y0, w, h = int(x) + l, int(base) + t, r - l, b - t
        H, W = img.shape[:2]
        if w <= 0 or h <= 0 or x0 >= W or y0 >= H:
            return
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((-l, -t), text, font=font, fill=255, anchor="ls")
        m = np.asarray(mask, np.float32)[:, :, None] / 255.0
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        m = m[ya - y0:yb - y0, xa - x0:xb - x0]
        roi = img[ya:yb, xa:xb, :3].astype(np.float32)
        col = np.array(_bgra(rgb)[:3], np.float32)
        img[ya:yb, xa:xb, :3] = (roi * (1 - m) + col * m).astype(np.uint8)


class Hud:
    def __init__(self, width: int, height: int, tag: str = "IQ-9075  ·  NPU", brand_mark: bool = False):
        """brand_mark: draw the small corner mark bottom-right (the app's own full-frame output).
        Leave it off when the HUD is a panel inside a composed frame that gets its own mark."""
        self.w, self.h, self.tag = width, height, tag
        self.bug = None
        if brand_mark:
            from brandmark import bug_rgba
            x, y, rgba = bug_rgba(width, height)   # white: the board composites this layer
                                                    # on the GPU, so it cannot see the corner
            self.bug = (x, y, np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]))   # RGBA -> BGRA
        self.u = max(height, 720) / 1080
        self.buf = np.zeros((height, width, 4), np.uint8)
        self._dirty, self._prev = [], []
        self.text = {k: _Text(os.path.join(FONT_DIR, v)) for k, v in FONTS.items()}

    def px(self, v):
        return max(1, int(round(v * self.u)))

    def mark(self, x1, y1, x2, y2, pad=6):
        p = self.px(pad)
        a, b = max(0, int(min(x1, x2)) - p), max(0, int(min(y1, y2)) - p)
        c, d = min(self.w, int(max(x1, x2)) + p + 1), min(self.h, int(max(y1, y2)) + p + 1)
        if c > a and d > b:
            self._dirty.append((a, b, c, d))

    # ------------------------------------------------------------ primitives
    def _rrect(self, img, x1, y1, x2, y2, r, color, t):
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
        for (cx, cy), ang in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                              ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)):
            cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, t, cv2.LINE_AA)

    def box(self, img, x1, y1, x2, y2, rgb, t, a=1.0):
        """A plain box, square corners, a thin ink edge outside the stroke (brand v4)."""
        self.mark(x1, y1, x2, y2, t + 6)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(INK, 0.5 * a), t + 2 * self.px(1.5), cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(rgb, a), t, cv2.LINE_AA)

    def label(self, img, x, y_bottom, text, fg, bg):
        size = max(15, self.px(24))
        padx, pady = self.px(11), self.px(9)
        f = self.text["semi"]
        ch = f.cap(size)
        w, h = padx + f.width(text, size) + padx, ch + 2 * pady
        x1 = int(min(max(0, x), self.w - w - 1)); y2 = int(min(max(h, y_bottom), self.h - 1))
        y1, x2 = y2 - h, x1 + w
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(bg), -1)
        f.put(img, text, x1 + padx, y1 + pady + ch, size, fg)

    def panel(self, img, x1, y1, x2, y2, edge=None):
        """An opaque ink plate (edge: kept for callers, no longer drawn: the state is in its text)."""
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(INK), -1)

    # ------------------------------------------------------------ scene
    def render(self, s: dict) -> np.ndarray:
        """s: t, clock, calibrated, calib (0..1), face (x1,y1,x2,y2) or None, eyes [(x,y)],
        phone (x1,y1,x2,y2) or None, away_s, closed_s, phone_s, eyes_available, alerts
        (most urgent first), limits {away, closed, phone}."""
        img = self.buf
        for x1, y1, x2, y2 in self._prev:
            img[y1:y2, x1:x2] = 0
        self._dirty = []
        pulse = 0.5 + 0.5 * math.cos(s["t"] * 2 * math.pi * 1.5)
        alerts = [a for a in s.get("alerts", []) if a in BANNER]
        counting = s["away_s"] > 0 or s["closed_s"] > 0
        state_rgb = T.ALERT if alerts else (T.WARN if counting else T.AZURE)
        # each alert reds its own box: the face box for the face alerts, the phone box for phone use
        face_alert = any(a != "phone" for a in alerts)
        face_rgb = T.ALERT if face_alert else (T.WARN if counting else T.AZURE)

        if s.get("face"):
            x1, y1, x2, y2 = (int(v) for v in s["face"])
            self.box(img, x1, y1, x2, y2, face_rgb, self.px(6 if face_alert else 4))
            if s.get("eyes_available", True):
                for (x, y) in s.get("eyes", []):
                    cv2.circle(img, (int(x), int(y)), self.px(3), _bgra(WHITE, 0.9), -1, cv2.LINE_AA)
                    self.mark(x - 5, y - 5, x + 5, y + 5)
        if s.get("phone"):
            x1, y1, x2, y2 = (int(v) for v in s["phone"])
            rgb = T.ALERT if "phone" in alerts else T.WARN
            self.box(img, x1, y1, x2, y2, rgb, self.px(6 if rgb == T.ALERT else 4))
            self.label(img, x1 - self.px(4), y1 - self.px(4), "Phone", rgb, INK)

        self._status(img, s, alerts, state_rgb)
        self._tag(img, s.get("clock", ""))
        alerts = [a for a in alerts if a in BANNER]   # eyes_unavailable shows in the panel only
        if alerts:
            self._banner(img, alerts[0], pulse if alerts[0] == "unresponsive" else 1.0)
        if self.bug is not None:
            x, y, b = self.bug
            h, w = b.shape[:2]
            region = img[y:y + h, x:x + w]
            over = b[:, :, 3] > region[:, :, 3]
            region[over] = b[over]
            self.mark(x, y, x + w, y + h, 0)
        self._prev = list(self._dirty)
        return img

    def _status(self, img, s, alerts, state_rgb):
        tb, ts = self.text["bold"], self.text["semi"]
        title_s, line_s, row_s = max(17, self.px(26)), max(15, self.px(22)), max(13, self.px(19))
        padx, pady, gap = self.px(16), self.px(14), self.px(12)
        if not s["calibrated"]:
            status = "Calibrating: look at the road"
        elif alerts:
            status = STATUS[alerts[0]]
        elif s["closed_s"] > 0:
            status = "Eyes closing"
        elif s["away_s"] > 0:
            status = "Looking away"
        else:
            status = "Attentive"
        lim = s["limits"]
        rows = [("Head away", s["away_s"], lim["away"], f"{s['away_s']:.1f} / {lim['away']:.1f} s"),
                ("Eyes closed", s["closed_s"], lim["closed"], f"{s['closed_s']:.1f} / {lim['closed']:.1f} s")
                if s.get("eyes_available", True) else ("Eyes", None, None, "not visible: sunglasses"),
                ("Phone", s["phone_s"], lim["phone"], f"{s['phone_s']:.0f} / {lim['phone']:.0f} s in 30 s")]
        label_w = max(ts.width(r[0], row_s) for r in rows)
        val_w = max(ts.width(r[3], row_s) for r in rows)
        bar_w = self.px(150)
        inner = max(tb.width("Driver monitor", title_s), ts.width(status, line_s),
                    label_w + gap + bar_w + gap + val_w)
        w = self.px(6) + padx + inner + padx
        row_h = ts.cap(row_s) + self.px(14)
        h = pady + tb.cap(title_s) + gap + ts.cap(line_s) + self.px(18) + row_h * len(rows) + pady
        x0, y0 = self.px(36), self.px(36)
        self.panel(img, x0, y0, x0 + w, y0 + h, state_rgb)
        xb = x0 + self.px(6) + padx
        yb = y0 + pady + tb.cap(title_s)
        tb.put(img, "Driver monitor", xb, yb, title_s, T.TEXT)
        yb += gap + ts.cap(line_s)
        ts.put(img, status, xb, yb, line_s, (T.TEXT if state_rgb == T.AZURE else state_rgb) if s["calibrated"] else T.TEXT_2)
        yb += self.px(18)
        for name, val, limit, txt in rows:
            yb += row_h
            ts.put(img, name, xb, yb, row_s, T.TEXT_2)
            bx = xb + label_w + gap
            by1, by2 = yb - ts.cap(row_s) + self.px(2), yb
            if val is not None:
                cv2.rectangle(img, (bx, by1), (bx + bar_w, by2), _bgra(T.LINE), -1)
                frac = min(1.0, val / limit) if limit else 0
                if frac > 0:
                    col = T.ALERT if frac >= 1.0 else T.WARN
                    cv2.rectangle(img, (bx, by1), (bx + int(bar_w * frac), by2), _bgra(col), -1)
                ts.put(img, txt, bx + bar_w + gap, yb, row_s, T.TEXT)
            else:
                ts.put(img, txt, bx, yb, row_s, T.WARN)

    def _tag(self, img, clock):
        ts = self.text["semi"]
        cs, padx = max(15, self.px(22)), self.px(16)
        label = self.tag + (f"   {clock}" if clock else "")
        w, h = padx + ts.width(label, cs) + padx, ts.cap(cs) + 2 * self.px(12)
        x, y = self.w - self.px(36) - w, self.px(36)
        self.panel(img, x, y, x + w, y + h)
        ts.put(img, label, x + padx, y + self.px(12) + ts.cap(cs), cs, T.TEXT)

    def _banner(self, img, kind, a):
        f = self.text["xbold"]
        size = max(24, self.px(48))
        text = BANNER[kind]
        padx, pady = self.px(36), self.px(22)
        w, h = f.width(text, size) + 2 * padx, f.cap(size) + 2 * pady
        x, y = (self.w - w) // 2, self.h - self.px(60) - h
        self.mark(x, y, x + w, y + h, 2)
        cv2.rectangle(img, (x, y), (x + w, y + h), _bgra(T.ALERT_FILL, 0.35 + 0.65 * a), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), _bgra(T.ALERT, 0.35 + 0.65 * a), self.px(2))
        f.put(img, text, x + padx, y + pady + f.cap(size), size, WHITE)


def clock_text(t: float) -> str:
    s = int(max(0, t))
    return f"{s // 60:02d}:{s % 60:02d}.{int((t % 1) * 10)}"


def blend(frame_bgr: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """CPU composite of the straight-alpha layer (what qtivcomposer does on the GPU)."""
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    out = frame_bgr.astype(np.float32) * (1.0 - a) + layer[:, :, :3].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
