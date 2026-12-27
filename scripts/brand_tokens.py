"""My brand tokens (v4, petrol and copper, since 14 Dec 2026) for Python renderers (OpenCV,
Pillow). Copied from my brand files so the board app (hud.py) runs
without them. The media renderers import the brand files themselves (brand_v4.py).

    import brand_tokens as T
    cv2.rectangle(img, p1, p2, T.bgr(T.PETROL), -1)

The v1 names at the end (PANEL, CARD, ACCENT_LINE, ...) map to the nearest v4 colour.
"""
import os

# the brand surface
INK = (13, 23, 21)           # #0D1715  label plates on footage, the darkest ground
PETROL = (23, 40, 37)        # #172825
PETROL_LIT = (29, 51, 46)    # #1D332E
TEAL = (34, 74, 68)          # #224A44
LINE = (49, 74, 69)          # #314A45  hairlines, plate borders, chart grid
HAZE = (111, 144, 138)       # #6F908A  connectors, baseline bars
TEXT = (242, 244, 238)       # #F2F4EE  bone
TEXT_2 = (172, 190, 185)     # #ACBEB9  secondary
ACCENT = (236, 138, 70)      # #EC8A46  copper: never on footage, never a fill behind text

# on footage (studio fine.py): azure counted, pink a second class
AZURE = (30, 158, 255)       # #1E9EFF
PINK = (255, 122, 200)       # #FF7AC8

# states, on the surface and on footage alike: green resolved, amber a running timer, red an alert
OK = (78, 214, 140)          # #4ED68C
WARN = (250, 202, 52)        # #FACA34
ALERT = (240, 52, 58)        # #F0343A  the alert's box and the chip's frame
ALERT_FILL = (178, 24, 32)   # #B21820  the alert chip, behind bone text

# v1 names, mapped to v4
BG = INK
PANEL = PETROL
CARD = PETROL_LIT
CARD_OURS = TEAL
CHIP = LINE
ARROW = HAZE
OURS_LINE = TEXT_2
ACCENT_LINE = ACCENT
ACCENT_GLOW = (112, 43, 27)  # #702B1B oxide

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf") for w in ("SemiBold", "Bold", "ExtraBold")}


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb
