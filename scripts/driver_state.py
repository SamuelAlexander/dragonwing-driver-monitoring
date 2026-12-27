"""Driver state from per-frame signals: the timing rules, with Euro NCAP's numbers.

Plain Python, no GStreamer, so it runs on any machine and in tests. Feed it one
`Signals` per frame, on the media clock (seconds of video for a file, wall time for a
camera), and it returns the frame's `State`; `events` collects every alert as it fires.

Thresholds and where they come from: docs/thresholds.md. In short (Euro NCAP Driver
Engagement protocol v1.2, "DE"):
  long distraction  head away from the road for 3.0 s       (DE 1.2.1: 3 to 4 s)
  microsleep        eyes closed for 1.5 s                   (DE 1.3.3: 1 to 2 s)
  sleep             eyes closed for 3.0 s                   (DE 1.3.4)
  unresponsive      eyes closed 6.0 s, or still away 3.0 s
                    after a distraction alert               (DE 1.3.5)
  phone use         phone in view 10 s within any 30 s      (VATS figures, DE 1.2.2)
  sunglasses        eye signals off, "eyes not visible"
                    notice                                  (DE 1.1.1.2: inform within 10 s)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import statistics


@dataclass
class Config:
    long_distraction_s: float = 3.0
    microsleep_s: float = 1.5
    sleep_s: float = 3.0
    unresponsive_eyes_s: float = 6.0
    unresponsive_after_warning_s: float = 3.0
    phone_window_s: float = 30.0
    phone_accum_s: float = 10.0
    calib_s: float = 10.0            # neutral pose from the first calib_s seconds with a face
    yaw_cone_deg: float = 25.0       # off-road beyond this many degrees left or right of neutral
    pitch_down_deg: float = 20.0     # ... or this far below neutral
    pitch_up_deg: float = 20.0       # ... or this far above
    pose_median_frames: int = 5      # head pose comes in 5.3 degree steps (w8a8); smooth it
    eye_closed_p: float = 0.5        # face_attrib_net eye_closeness, class "closed"
    eye_pitch_gate_deg: float = 8.0  # eyes count as closed only with the head this close to neutral
                                     # pitch: looking down lowers the lids, and face_attrib_net then
                                     # reports "closed" (89% of the frames of reading at a desk).
                                     # Euro NCAP's (micro)sleep tests use a neutral head (SD 202 4.1.2)
    eye_pitch_gate_up_deg: float = 8.0   # the same gate above neutral pitch (head tipped back)
    eye_abs_yaw_deg: float = 30.0    # eye and sunglasses scores count only with the face this close
                                     # to frontal *to the camera*: beyond it the face box slides onto
                                     # cheek and ear and the crop holds no eye (seen on a sheet of
                                     # crops, 2026-12-10: good at 26 deg, garbage from 48 deg).
                                     # Calibration skips such frames too.
    eye_median_frames: int = 3       # one flickering frame does not open or close the eyes
    eye_grace_s: float = 0.1         # a single open frame inside a closure does not reset it
    away_grace_s: float = 0.2        # nor does one on-road frame inside a glance away
    sunglasses_p: float = 0.5
    sunglasses_on_s: float = 1.0     # sunglasses seen this long -> eye signals off
    phone_conf: float = 35.0         # YOLOX "cell phone" confidence, percent
    perclos_window_s: float = 60.0   # PERCLOS: share of the last minute with the eyes closed.
                                     # Shown, not alerted on: Euro NCAP gives no PERCLOS limit


@dataclass
class Signals:
    t: float
    face: bool
    pitch: float | None = None       # degrees
    yaw: float | None = None
    eye_closed_p: float | None = None
    sunglasses_p: float | None = None
    phone_conf: float | None = None  # best "cell phone" box this frame, percent


@dataclass
class Event:
    t: float
    kind: str        # distraction, microsleep, sleep, unresponsive, phone, eyes_unavailable
    level: int       # 1 amber (distraction, phone, notice), 2 red (sleep), 3 red flashing


@dataclass
class State:
    t: float
    calibrated: bool
    off_road: bool
    eyes_closed: bool
    eyes_available: bool
    phone: bool
    away_s: float
    closed_s: float
    phone_s: float
    alerts: list[str] = field(default_factory=list)
    level: int = 0
    perclos: float | None = None     # None until the eyes have been visible for a while


LEVEL = {"distraction": 1, "phone": 1, "eyes_unavailable": 1,
         "microsleep": 2, "sleep": 2, "unresponsive": 3}


class Timer:
    """How long a condition has held, tolerating dropouts shorter than grace_s."""

    def __init__(self, grace_s: float):
        self.grace_s = grace_s
        self.start: float | None = None
        self.last_true: float | None = None

    def update(self, t: float, cond: bool) -> float:
        if cond:
            if self.start is None or (self.last_true is not None and t - self.last_true > self.grace_s):
                self.start = t
            self.last_true = t
        elif self.last_true is not None and t - self.last_true > self.grace_s:
            self.start = self.last_true = None
        return self.elapsed(t)

    def elapsed(self, t: float) -> float:
        if self.start is None:
            return 0.0
        return (self.last_true if self.last_true is not None else t) - self.start

    def running(self) -> bool:
        return self.start is not None


class DriverMonitor:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        c = self.cfg
        self.events: list[Event] = []
        self.neutral: tuple[float, float] | None = None
        self._calib: list[tuple[float, float]] = []
        self._calib_t0: float | None = None
        self._pitch = deque(maxlen=c.pose_median_frames)
        self._yaw = deque(maxlen=c.pose_median_frames)
        self._eye = deque(maxlen=c.eye_median_frames)
        self._sun = deque(maxlen=c.eye_median_frames)
        self.away = Timer(c.away_grace_s)
        self.closed = Timer(c.eye_grace_s)
        self.sun = Timer(0.3)
        self._phone_frames: deque[tuple[float, float]] = deque()  # (t, dt) while a phone is seen
        self._eye_time: deque[tuple[float, float, bool]] = deque()  # (t, dt, closed), eyes visible
        self._last_t: float | None = None
        self._fired: set[str] = set()        # alerts active in the current episode
        self._warned_at: float | None = None  # distraction alert time, for "unresponsive"

    # -- helpers ---------------------------------------------------------------
    def _fire(self, t: float, kind: str):
        if kind not in self._fired:
            self._fired.add(kind)
            self.events.append(Event(t, kind, LEVEL[kind]))

    def _calibrate(self, s: Signals):
        if self.neutral is not None or not s.face or s.pitch is None:
            return
        if s.yaw is None or abs(s.yaw) > self.cfg.eye_abs_yaw_deg:
            return                         # a profile start must not become "on the road"
        if self._calib_t0 is None:
            self._calib_t0 = s.t
        self._calib.append((s.pitch, s.yaw))
        if s.t - self._calib_t0 >= self.cfg.calib_s:
            self.neutral = (statistics.median(p for p, _ in self._calib),
                            statistics.median(y for _, y in self._calib))

    # -- per frame ---------------------------------------------------------------
    def update(self, s: Signals) -> State:
        c = self.cfg
        dt = 0.0 if self._last_t is None else max(0.0, s.t - self._last_t)
        self._last_t = s.t
        self._calibrate(s)

        # head: off the road when the smoothed pose leaves the cone, or the face is lost
        if s.face and s.pitch is not None:
            self._pitch.append(s.pitch); self._yaw.append(s.yaw)
        off_road, head_level = False, False
        if self.neutral is not None:
            if not s.face:
                off_road = True
            elif self._pitch:
                p = statistics.median(self._pitch) - self.neutral[0]
                y = statistics.median(self._yaw) - self.neutral[1]
                off_road = abs(y) > c.yaw_cone_deg or p < -c.pitch_down_deg or p > c.pitch_up_deg
                head_level = -c.eye_pitch_gate_deg <= p <= c.eye_pitch_gate_up_deg

        # eyes: unavailable behind sunglasses; closed only counts with the head on the road.
        # The sunglasses state holds while the head is off the road: face_attrib_net reads profile
        # faces as sunglasses on 43-50% of frames on two stock clips, and distraction covers that time.
        turned_now = (self.neutral is not None and s.yaw is not None
                      and abs(s.yaw - self.neutral[1]) > c.yaw_cone_deg)   # unsmoothed, no lag
        facing = s.face and s.yaw is not None and abs(s.yaw) <= c.eye_abs_yaw_deg
        if facing and s.sunglasses_p is not None and not off_road and not turned_now:
            self._sun.append(s.sunglasses_p)
        sun_now = bool(self._sun) and statistics.median(self._sun) > c.sunglasses_p
        eyes_available = self.sun.update(s.t, sun_now) < c.sunglasses_on_s
        if facing and s.eye_closed_p is not None:
            self._eye.append(s.eye_closed_p)
        eyes_closed = (eyes_available and facing and not off_road and head_level and bool(self._eye)
                       and statistics.median(self._eye) > c.eye_closed_p)

        # PERCLOS over the frames where the eyes could be judged (face, no sunglasses)
        if facing and eyes_available and self._eye:
            self._eye_time.append((s.t, dt, eyes_closed))
        while self._eye_time and self._eye_time[0][0] < s.t - c.perclos_window_s:
            self._eye_time.popleft()
        seen = sum(d for _, d, _ in self._eye_time)
        perclos = (sum(d for _, d, k in self._eye_time if k) / seen) if seen >= 5.0 else None

        away_s = self.away.update(s.t, off_road)
        closed_s = self.closed.update(s.t, eyes_closed)

        # phone: time with a phone in view inside the sliding window
        if s.phone_conf is not None and s.phone_conf >= c.phone_conf:
            self._phone_frames.append((s.t, dt))
        while self._phone_frames and self._phone_frames[0][0] < s.t - c.phone_window_s:
            self._phone_frames.popleft()
        phone_s = sum(d for _, d in self._phone_frames)

        # episodes end when their condition clears, so the next one can alert again
        if not self.away.running():
            self._fired -= {"distraction"}
            self._warned_at = None
        if not self.closed.running():
            self._fired -= {"microsleep", "sleep"}
        if not self.away.running() and not self.closed.running():
            self._fired -= {"unresponsive"}
        if phone_s < c.phone_accum_s:
            self._fired -= {"phone"}
        if eyes_available:
            self._fired -= {"eyes_unavailable"}

        if self.neutral is not None:
            if away_s >= c.long_distraction_s:
                self._fire(s.t, "distraction")
                if self._warned_at is None:
                    self._warned_at = s.t
                if s.t - self._warned_at >= c.unresponsive_after_warning_s:
                    self._fire(s.t, "unresponsive")
            if closed_s >= c.microsleep_s:
                self._fire(s.t, "microsleep")
            if closed_s >= c.sleep_s:
                self._fire(s.t, "sleep")
            if closed_s >= c.unresponsive_eyes_s:
                self._fire(s.t, "unresponsive")
        if phone_s >= c.phone_accum_s:
            self._fire(s.t, "phone")
        if not eyes_available:
            self._fire(s.t, "eyes_unavailable")

        alerts = sorted(self._fired, key=lambda k: -LEVEL[k])
        return State(t=s.t, calibrated=self.neutral is not None, off_road=off_road,
                     eyes_closed=eyes_closed, eyes_available=eyes_available, phone=bool(self._phone_frames)
                     and self._phone_frames[-1][0] == s.t, away_s=away_s, closed_s=closed_s,
                     phone_s=phone_s, alerts=alerts, level=max((LEVEL[a] for a in alerts), default=0),
                     perclos=perclos)
