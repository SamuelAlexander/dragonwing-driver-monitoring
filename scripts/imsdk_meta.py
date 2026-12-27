"""Read and write IMSDK object-detection metadata (the `text/x-raw` stream).

`qtimlpostprocess` emits one text buffer per frame and `qtiobjtracker` adds a
`tracking-id` to every box. Each buffer holds a serialized GstValueList with one
`ObjectDetection` GstStructure, whose `bounding-boxes` field is an array of
per-object structures, each serialized (and escaped) once more inside it:

    { (structure)"ObjectDetection\\,\\ timestamp\\=\\(guint64\\)50966666666\\, ...
      bounding-boxes\\=\\(structure\\)\\<\\ \\"person\\\\\\,\\\\\\ confidence ..." }

Unescaped, one box reads:

    person, confidence=(double)92.48, color=(uint)16711935, id=(uint)256,
    rectangle=(float)< 0.116, 0.170, 0.288, 0.813 >, tracking-id=(uint)29;

`rectangle` is (x, y, width, height), normalized to [0, 1]; `color` is 0xRRGGBBAA.
The parser is plain Python (no GStreamer import), so the analytics can be tested
on any machine; `serialize()` writes the same format back, so Python can relabel
or recolour boxes before `qtimetamux` and `qtivoverlay` draw them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Characters GStreamer leaves unescaped when it serializes a string
# (gst_value_serialize_string): letters, digits and _-+/:.
_SAFE = re.compile(r"[A-Za-z0-9_\-+/:.]")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
_FIELD = re.compile(r"([A-Za-z][\w\-]*)=\(([\w]+)\)(<[^>]*>|[^,;]+)")


def _unescape(s: str) -> str:
    """Drops one level of backslash escaping."""
    return re.sub(r"\\(.)", r"\1", s)


def _escape(s: str) -> str:
    """Adds one level of GStreamer string escaping."""
    return "".join(c if _SAFE.match(c) else "\\" + c for c in s)


@dataclass
class Box:
    """One detected (and possibly tracked) object, coordinates normalized 0-1."""

    label: str
    confidence: float
    x: float
    y: float
    w: float
    h: float
    track_id: int | None = None
    color: int = 0x00FF00FF   # 0xRRGGBBAA
    det_id: int = 0           # per-frame object id assigned by postprocess

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass
class Frame:
    """All boxes for one video frame."""

    timestamp_ns: int
    boxes: list[Box] = field(default_factory=list)


def _parse_box(text: str) -> Box | None:
    label, _, rest = text.partition(",")
    fields = {k: (t, v.strip()) for k, t, v in _FIELD.findall(rest)}
    if "rectangle" not in fields:
        return None
    x, y, w, h = (float(v) for v in fields["rectangle"][1].strip("<> ").split(","))
    tid = fields.get("tracking-id")
    return Box(
        label=label.strip(),
        confidence=float(fields.get("confidence", ("", "0"))[1]),
        x=x, y=y, w=w, h=h,
        track_id=int(tid[1]) if tid else None,
        color=int(fields.get("color", ("", str(0x00FF00FF)))[1]),
        det_id=int(fields.get("id", ("", "0"))[1]),
    )


def parse(payload: bytes | str) -> Frame:
    """Parses one text buffer from qtimlpostprocess / qtiobjtracker."""
    if isinstance(payload, bytes):
        payload = payload.rstrip(b"\x00").decode("utf-8", "replace")
    m = _QUOTED.search(payload)
    if not m:
        return Frame(0)
    det = _unescape(m.group(1))       # the ObjectDetection structure
    ts = re.search(r"timestamp=\(guint64\)(\d+)", det)
    frame = Frame(int(ts.group(1)) if ts else 0)
    bb = det.find("bounding-boxes=(structure)<")
    if bb >= 0:
        for q in _QUOTED.finditer(det, bb):
            box = _parse_box(_unescape(q.group(1)))
            if box:
                frame.boxes.append(box)
    return frame


def _box_text(b: Box) -> str:
    s = (f"{b.label}, confidence=(double){b.confidence}, color=(uint){b.color}, "
         f"id=(uint){b.det_id}, rectangle=(float)< {b.x}, {b.y}, {b.w}, {b.h} >")
    if b.track_id is not None:
        s += f", tracking-id=(uint){b.track_id}"
    return s + ";"


def serialize(frame: Frame) -> bytes:
    """Writes a Frame back in the format qtimetamux accepts (NUL-terminated)."""
    if frame.boxes:
        boxes = "(structure)< " + ", ".join(f'"{_escape(_box_text(b))}"'
                                            for b in frame.boxes) + " >"
    else:
        boxes = "(int)<  >"
    det = (f"ObjectDetection, timestamp=(guint64){frame.timestamp_ns}, "
           f"sequence-index=(uint)1, sequence-num-entries=(uint)1, "
           f"bounding-boxes={boxes};")
    return f'{{ (structure)"{_escape(det)}" }}'.encode() + b"\x00"


def label_safe(text: str) -> str:
    """Labels travel inside escaped structures; keep them to safe characters."""
    return re.sub(r"[^A-Za-z0-9_\-+/:.]", ".", text)


# ---- PoseEstimation (lite-3dmm: 68 face landmarks plus head pose) ----

@dataclass
class Pose:
    """One pose from qtimlpostprocess (lite-3dmm here).

    Keypoints are (x, y) normalized to the region of interest the model was given,
    which for a second-stage model is the parent detection's box (see to_frame()).
    lite-3dmm also writes head pose into `xtraparams` in radians; its pitch carries a
    +pi offset (ml-postprocess-lite-3dmm.cc), removed here.
    """

    confidence: float
    keypoints: list[tuple[float, float]]
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    parent_id: int | None = None

    def to_frame(self, box: "Box") -> list[tuple[float, float]]:
        """Keypoints in frame coordinates (0-1), given the parent detection box."""
        return [(box.x + x * box.w, box.y + y * box.h) for x, y in self.keypoints]


_NUM = r"\(\w+\)(-?[\d.eE+-]+)"


def parse_poses(payload: bytes | str) -> tuple[int, list[Pose]]:
    """Parses one PoseEstimation text buffer. Returns (timestamp_ns, poses)."""
    if isinstance(payload, bytes):
        payload = payload.rstrip(b"\x00").decode("utf-8", "replace")
    m = _QUOTED.search(payload)
    if not m:
        return 0, []
    top = _unescape(m.group(1))
    ts = re.search(r"timestamp=\(guint64\)(\d+)", top)
    parent = re.search(r"parent-id=\(int\)(-?\d+)", top)
    poses = []
    start = top.find("poses=(structure)<")
    if start >= 0:
        for q in _QUOTED.finditer(top, start):
            p = _unescape(q.group(1))            # one pose structure
            conf = re.match(r"[^,]*,\s*confidence=" + _NUM, p)
            kps = []
            kstart = p.find("keypoints=(structure)<")
            if kstart >= 0:
                for kq in _QUOTED.finditer(p, kstart):
                    k = _unescape(kq.group(1))
                    if not k.startswith(("unknown", "") ) or "x=" not in k:
                        continue
                    x = re.search(r"\bx=" + _NUM, k); y = re.search(r"\by=" + _NUM, k)
                    if x and y:
                        kps.append((float(x.group(1)), float(y.group(1))))
            xp = {}
            xm = re.search(r'xtraparams=\(structure\)"((?:[^"\\]|\\.)*)"', p)
            if xm:
                for name in ("pitch", "yaw", "roll"):
                    v = re.search(name + r"=" + _NUM, _unescape(xm.group(1)))
                    if v:
                        xp[name] = float(v.group(1))
            poses.append(Pose(
                confidence=float(conf.group(1)) if conf else 0.0,
                keypoints=kps,
                pitch=(xp["pitch"] - __import__("math").pi) if "pitch" in xp else None,
                yaw=xp.get("yaw"), roll=xp.get("roll"),
                parent_id=int(parent.group(1)) if parent else None))
    return (int(ts.group(1)) if ts else 0), poses
