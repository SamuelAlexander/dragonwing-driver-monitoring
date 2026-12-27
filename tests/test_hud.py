"""The board overlay's box colours: each alert reds only its own box (no board needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import brand_tokens as T
from hud import Hud

FACE, PHONE = (800, 300, 1100, 650), (1200, 600, 1320, 800)


def colours(alerts, away_s=0.0, closed_s=0.0, phone=True):
    """Render one 1080p HUD layer; return the RGB on the face box's and phone box's top edges."""
    s = dict(t=12.0, clock="00:12", calibrated=True, calib=1.0, face=FACE, eyes=[(900, 420), (1000, 420)],
             phone=PHONE if phone else None, away_s=away_s, closed_s=closed_s, phone_s=0.0,
             eyes_available=True, alerts=alerts, limits=dict(away=3.0, closed=1.5, phone=10.0))
    img = Hud(1920, 1080).render(s)

    def rgb(box):
        b, g, r, _ = img[box[1], (box[0] + box[2]) // 2]
        return (int(r), int(g), int(b))
    return rgb(FACE), rgb(PHONE) if phone else None


def test_clear():
    assert colours([]) == (T.AZURE, T.WARN)


def test_counting_face_amber():
    assert colours([], closed_s=0.8)[0] == T.WARN
    assert colours([], away_s=1.2)[0] == T.WARN


def test_face_alert_reds_face_only():
    assert colours(["microsleep"]) == (T.ALERT, T.WARN)
    assert colours(["distraction"], away_s=3.1) == (T.ALERT, T.WARN)


def test_phone_alert_reds_phone_only():
    assert colours(["phone"]) == (T.AZURE, T.ALERT)
    assert colours(["phone"], away_s=1.0) == (T.WARN, T.ALERT)


def test_both_alerts():
    assert colours(["distraction", "phone"], away_s=3.1) == (T.ALERT, T.ALERT)


def test_eyes_unavailable_is_no_alert():
    # eyes_unavailable is not in BANNER: the face box stays in its timer colour
    assert colours(["eyes_unavailable"])[0] == T.AZURE
