"""Turn one frame's signals and the monitor's state into the overlay's scene dict."""
from __future__ import annotations

from driver_state import Config, State


def f(v):
    return float(v) if v not in ("", None) else None


def scene(row: dict, st: State, cfg: Config, calib_progress: float = 1.0) -> dict:
    face = eyes = phone = None
    if row.get("face") in ("1", 1, True) and f(row.get("face_x")) is not None:
        x, y, w, h = (f(row[k]) for k in ("face_x", "face_y", "face_w", "face_h"))
        face = (x, y, x + w, y + h)
        if f(row.get("lx36")) is not None:
            eyes = [(f(row[f"lx{k}"]), f(row[f"ly{k}"])) for k in range(36, 48)]
    if f(row.get("phone_conf")) is not None and f(row["phone_conf"]) >= cfg.phone_conf:
        x, y, w, h = (f(row[k]) for k in ("phone_x", "phone_y", "phone_w", "phone_h"))
        phone = (x, y, x + w, y + h)
    return {"t": st.t, "calibrated": st.calibrated, "calib": calib_progress, "face": face,
            "eyes": eyes or [], "phone": phone, "away_s": st.away_s, "closed_s": st.closed_s,
            "phone_s": st.phone_s, "eyes_available": st.eyes_available, "alerts": st.alerts,
            "limits": {"away": cfg.long_distraction_s, "closed": cfg.microsleep_s,
                       "phone": cfg.phone_accum_s}}
