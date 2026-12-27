"""Timing rules on synthetic 30 FPS signal sequences (no board, no models)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from driver_state import DriverMonitor, Signals

FPS = 30.0


def run(segments, start_pose=(-15.0, 5.0)):
    """segments: list of (seconds, dict of signal overrides). Returns (monitor, event list)."""
    m, t = DriverMonitor(), 0.0
    base = dict(face=True, pitch=start_pose[0], yaw=start_pose[1], eye_closed_p=0.01,
                sunglasses_p=0.0, phone_conf=None)
    for dur, over in [(11.0, {})] + segments:     # 11 s of calibration first
        for _ in range(int(round(dur * FPS))):
            m.update(Signals(t=t, **{**base, **over}))
            t += 1 / FPS
    return m, [(e.kind, round(e.t - 11.0, 2)) for e in m.events]


def kinds(ev):
    return [k for k, _ in ev]


def at(ev, kind):
    return next(t for k, t in ev if k == kind)


def test_microsleep_only():
    _, ev = run([(2.5, {"eye_closed_p": 0.95}), (5, {})])
    assert kinds(ev) == ["microsleep"]
    assert 1.5 <= at(ev, "microsleep") <= 1.5 + 0.2   # SD 202 tolerance


def test_sleep_escalates_to_unresponsive():
    _, ev = run([(7, {"eye_closed_p": 0.95}), (5, {})])
    assert kinds(ev) == ["microsleep", "sleep", "unresponsive"]
    assert 3.0 <= at(ev, "sleep") <= 3.2
    assert 6.0 <= at(ev, "unresponsive") <= 6.2


def test_long_distraction():
    _, ev = run([(5, {"yaw": 50.0}), (5, {})])
    assert kinds(ev) == ["distraction"]
    assert 3.0 <= at(ev, "distraction") <= 3.2


def test_unresponsive_after_distraction_warning():
    _, ev = run([(7, {"yaw": 50.0}), (5, {})])
    assert kinds(ev) == ["distraction", "unresponsive"]
    assert 6.0 <= at(ev, "unresponsive") <= 6.2


def test_face_lost_counts_as_away():
    _, ev = run([(4, {"face": False, "pitch": None, "yaw": None, "eye_closed_p": None})])
    assert kinds(ev) == ["distraction"]


def test_blinks_and_mirror_glances_do_not_alert():
    seg = []
    for _ in range(6):
        seg += [(0.3, {"eye_closed_p": 0.95}), (3, {}), (1.5, {"yaw": 40.0}), (4, {})]
    _, ev = run(seg)
    assert ev == []


def test_one_open_frame_does_not_reset_a_closure():
    _, ev = run([(1.0, {"eye_closed_p": 0.95}), (1 / FPS, {"eye_closed_p": 0.1}),
                 (1.0, {"eye_closed_p": 0.95}), (3, {})])
    assert kinds(ev) == ["microsleep"]


def test_head_down_is_distraction_not_sleep():
    # Looking down at a lap reads as "eyes closed" to face_attrib_net; it must not count.
    _, ev = run([(5, {"pitch": -45.0, "eye_closed_p": 0.99}), (4, {})])
    assert kinds(ev) == ["distraction"]


def test_sunglasses_gate_eye_signals_but_not_head():
    sun = {"sunglasses_p": 0.9}
    _, ev = run([(3, sun), (4, {**sun, "eye_closed_p": 0.95}), (4, sun),
                 (5, {**sun, "yaw": 50.0}), (4, sun)])
    assert kinds(ev) == ["eyes_unavailable", "distraction"]
    assert at(ev, "eyes_unavailable") <= 10.0        # DE 1.1.1.2: inform within 10 s


def test_phone_accumulates_over_window():
    _, ev = run([(4, {"phone_conf": 60.0}), (2, {}), (4, {"phone_conf": 60.0}), (2, {}),
                 (4, {"phone_conf": 60.0}), (3, {})])
    assert kinds(ev) == ["phone"]
    assert 13.5 <= at(ev, "phone") <= 14.5           # 10 s of phone time, reached in the third stint


def test_weak_phone_detections_ignored():
    _, ev = run([(15, {"phone_conf": 20.0})])
    assert ev == []


def test_no_alerts_before_calibration():
    m = DriverMonitor()
    for i in range(int(5 * FPS)):
        m.update(Signals(t=i / FPS, face=True, pitch=-15, yaw=60, eye_closed_p=0.95, sunglasses_p=0))
    assert m.events == []


def test_reading_posture_is_not_microsleep():
    # Head 11 degrees down (inside the road cone) with lowered lids: no eye alert.
    _, ev = run([(5, {"pitch": -26.5, "eye_closed_p": 0.98}), (4, {})])
    assert ev == []


def test_one_pose_step_down_still_counts_eyes():
    # One 5.3 degree quantization step below neutral is still a level head.
    _, ev = run([(2.5, {"pitch": -20.3, "eye_closed_p": 0.95}), (4, {})])
    assert kinds(ev) == ["microsleep"]


def test_perclos_share_of_last_minute():

    m, t = DriverMonitor(), 0.0
    base = dict(face=True, pitch=-15.0, yaw=5.0, sunglasses_p=0.0, phone_conf=None)
    st = None
    # 11 s calibration, then 60 s with the eyes closed 1 s in every 5 s: PERCLOS about 0.2
    for i in range(int(71 * FPS)):
        closed = t > 11.0 and (t - 11.0) % 5.0 < 1.0
        st = m.update(Signals(t=t, eye_closed_p=0.95 if closed else 0.01, **base))
        t += 1 / FPS
    assert st.perclos is not None and 0.17 <= st.perclos <= 0.23


def test_perclos_ignores_sunglasses_time():
    m, t = DriverMonitor(), 0.0
    st = None
    for i in range(int(40 * FPS)):
        st = m.update(Signals(t=t, face=True, pitch=-15.0, yaw=5.0, eye_closed_p=0.95,
                              sunglasses_p=0.9, phone_conf=None))
        t += 1 / FPS
    assert st.perclos is None


def test_phone_label_spellings():
    import importlib, sys, types
    for m in ("gi", "gi.repository"):
        sys.modules.setdefault(m, types.ModuleType(m))
    gi = sys.modules["gi"]; gi.require_version = lambda *a: None
    rep = sys.modules["gi.repository"]
    for n in ("Gst", "GstPbutils", "GLib"):
        setattr(rep, n, None)
    dms_frames = importlib.import_module("dms_frames")
    for s in ("cell phone", "cell.phone", "cell-phone", "Cell_Phone", " cell phone "):
        assert dms_frames.is_phone(s)
    assert not dms_frames.is_phone("phone") and not dms_frames.is_phone("remote")


def test_profile_sunglasses_score_does_not_switch_eyes_off():
    _, ev = run([(2, {}), (4, {"yaw": 60.0, "sunglasses_p": 0.9}), (3, {})])
    assert kinds(ev) == ["distraction"]


def test_profile_start_does_not_calibrate_and_eyes_need_a_frontal_face():
    m, t = DriverMonitor(), 0.0
    for _ in range(int(12 * FPS)):        # 12 s in profile, eyes read as closed
        m.update(Signals(t=t, face=True, pitch=0.0, yaw=75.0, eye_closed_p=1.0, sunglasses_p=0.8))
        t += 1 / FPS
    assert m.neutral is None and not m.events


def test_eyes_ignored_beyond_absolute_yaw_even_if_neutral_is_there():
    # camera off to the side: neutral at 28 deg; turning 6 deg further passes the cone but not 30 deg
    _, ev = run([(3, {"yaw": 34.0, "eye_closed_p": 0.95}), (3, {})], start_pose=(-5.0, 28.0))
    assert "microsleep" not in kinds(ev)
