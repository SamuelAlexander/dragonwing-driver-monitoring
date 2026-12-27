#!/usr/bin/env python3
"""Per-frame driver signals from a video file, all models on the NPU, one CSV row per frame.

Runs inside the QIM SDK 2.1 container. The pipeline:

  file -> hw decode -> tee -+-> face_det_lite -> qfd post-process --(face box)--+
                            |                                                    v
                            +------------------------------------------> qtimetamux -> tee -+-> crop face -> facemap_3dmm   -> raw tensor -> Python
                                                                                            +-> crop face -> face_attrib_net -> raw tensor -> Python
                                                                                            +-> full frame -> YOLOX -> yolov8 post-process -> Python

The face box crop is done by qtimlvconverter (roi mode) from the metadata qtimetamux
attaches. facemap_3dmm's 265 values are decoded in Python (scripts/facemesh.py) into 68
landmarks and head pose; face_attrib_net's outputs are read raw because IMSDK has no
post-processor that exposes them (its `qfr` module computes them only for faces it has
recognised, and only logs them).

usage: dms_frames.py VIDEO OUT.csv [--cpu]
"""
from __future__ import annotations

import argparse, csv, math, os, sys, time
from collections import Counter
import numpy as np
import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstPbutils", "1.0")
from gi.repository import Gst, GstPbutils, GLib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imsdk_meta
from facemesh import FaceMesh, mouth_open_ratio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = "/home/qimsdk/Downloads/qimsdk_samples"
QNN = ("delegate=external external-delegate-path=libQnnTFLiteDelegate.so "
       "external-delegate-options=QNNExternalDelegate,backend_type=htp;")


def gov() -> str:
    try:
        return open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        return "unknown"


OBJ_LABELS: Counter = Counter()   # every YOLOX label seen this run, printed at the end


def is_phone(label: str) -> bool:
    """COCO "cell phone", however it arrives: IMSDK's yolox.json metadata says "cell.phone"."""
    return label.lower().replace("-", " ").replace("_", " ").replace(".", " ").strip() == "cell phone"


def labels_seen() -> str:
    return ", ".join(f"{k} {v}" for k, v in OBJ_LABELS.most_common(8)) or "none"


def softmax1(v):
    """P(class 1) from two logits."""
    a, b = float(v[0]), float(v[1])
    m = max(a, b)
    return math.exp(b - m) / (math.exp(a - m) + math.exp(b - m))


def build(video: str, cpu: bool) -> str:
    dlg = "" if cpu else QNN
    return f"""
filesrc location={video} ! qtdemux name=dmx dmx.video_0 ! queue ! h264parse
 ! v4l2h264dec capture-io-mode=dmabuf output-io-mode=dmabuf ! video/x-raw,format=NV12 ! queue ! tee name=t1
t1. ! queue ! m1.
t1. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={S}/models/face_det_lite_quantized.tflite {dlg} ! queue
 ! qtimlpostprocess module=qfd results=1 labels={S}/labels/face_detection.json settings="{{\\"confidence\\": 40.0}}"
 ! text/x-raw ! queue ! tee name=td
td. ! queue ! m1.
td. ! queue ! appsink name=det emit-signals=true sync=false async=false max-buffers=0
qtimetamux name=m1 ! queue ! tee name=t2
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/facemap_3dmm_quantized.tflite {dlg} ! queue
 ! appsink name=mesh emit-signals=true sync=false async=false max-buffers=0
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/face_attrib_net_quantized.tflite {dlg} ! queue
 ! appsink name=attr emit-signals=true sync=false async=false max-buffers=0
t2. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={S}/models/yolox_quantized.tflite {dlg} ! queue
 ! qtimlpostprocess module=yolov8 results=20 labels={S}/labels/yolox.json settings="{{\\"confidence\\": 20.0}}"
 ! text/x-raw ! queue ! appsink name=obj emit-signals=true sync=false async=false max-buffers=0
"""


def run(video: str, cpu: bool):
    Gst.init(None)
    info = GstPbutils.Discoverer.new(10 * Gst.SECOND).discover_uri("file://" + os.path.abspath(video))
    vs = info.get_video_streams()[0]
    W, H = vs.get_width(), vs.get_height()
    fps = vs.get_framerate_num() / max(vs.get_framerate_denom(), 1)

    got = {}  # pts -> {branch: bytes}

    def on_sample(sink, name):
        try:
            buf = sink.emit("pull-sample").get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            data = bytes(m.data) if ok else b""
            if ok:
                buf.unmap(m)
            got.setdefault(buf.pts, {})[name] = data
        except Exception:
            import traceback; traceback.print_exc()
        return Gst.FlowReturn.OK

    pipe = Gst.parse_launch(build(os.path.abspath(video), cpu))
    for n in ("det", "mesh", "attr", "obj"):
        pipe.get_by_name(n).connect("new-sample", on_sample, n)
    loop = GLib.MainLoop()
    bus = pipe.get_bus(); bus.add_signal_watch()
    err = []
    def on_msg(_, m):
        if m.type == Gst.MessageType.EOS:
            loop.quit()
        elif m.type == Gst.MessageType.ERROR:
            err.append(str(m.parse_error())); loop.quit()
    bus.connect("message", on_msg)
    t0 = time.perf_counter()
    pipe.set_state(Gst.State.PLAYING)
    loop.run()
    wall = time.perf_counter() - t0
    pipe.set_state(Gst.State.NULL)
    if err:
        sys.exit("pipeline error: " + err[0])
    return got, (W, H, fps), wall


def frame_row(i: int, pts: int, g: dict, size, mesh_dec: FaceMesh) -> dict:
    """One frame's branch outputs (raw bytes by branch name) -> one CSV row."""
    W, H, _ = size
    r = {"frame": i, "t_s": round(pts / 1e9, 4)}
    boxes = imsdk_meta.parse(g.get("det", b"")).boxes
    face = boxes[0] if boxes else None
    r["face"] = int(face is not None)
    if face:
        x0, y0, x1, y1 = face.x * W, face.y * H, (face.x + face.w) * W, (face.y + face.h) * H
        r.update(face_x=round(x0, 1), face_y=round(y0, 1), face_w=round(x1 - x0, 1),
                 face_h=round(y1 - y0, 1), face_conf=round(face.confidence, 1))
        mesh = np.frombuffer(g.get("mesh", b""), np.float32)
        if mesh.size == 265:
            lmk, (pitch, yaw, roll) = mesh_dec.decode(mesh, (x0, y0, x1, y1))
            r.update(pitch_deg=round(math.degrees(pitch), 2), yaw_deg=round(math.degrees(yaw), 2),
                     roll_deg=round(math.degrees(roll), 2), mouth_open=round(mouth_open_ratio(lmk), 3))
            for k, (x, y) in enumerate(lmk):
                r[f"lx{k}"], r[f"ly{k}"] = round(float(x), 1), round(float(y), 1)
        attr = np.frombuffer(g.get("attr", b""), np.float32)
        if attr.size == 552:
            r.update(eye_closed_p=round(softmax1(attr[544:546]), 4),
                     glasses_p=round(softmax1(attr[546:548]), 4),
                     mask_p=round(softmax1(attr[548:550]), 4),
                     sunglasses_p=round(float(attr[551]), 4))  # already a softmax in the graph
    objs = imsdk_meta.parse(g.get("obj", b"")).boxes
    OBJ_LABELS.update(b.label for b in objs)
    phones = [b for b in objs if is_phone(b.label)]
    r["phones"] = len(phones)
    if phones:
        p = max(phones, key=lambda b: b.confidence)
        r.update(phone_conf=round(p.confidence, 1), phone_x=round(p.x * W, 1), phone_y=round(p.y * H, 1),
                 phone_w=round(p.w * W, 1), phone_h=round(p.h * H, 1))
    return r


def rows(got, size, mesh_dec: FaceMesh):
    for i, pts in enumerate(sorted(got)):
        yield frame_row(i, pts, got[pts], size, mesh_dec)


FIELDS = (["frame", "t_s", "face", "face_x", "face_y", "face_w", "face_h", "face_conf",
           "pitch_deg", "yaw_deg", "roll_deg", "eye_closed_p", "sunglasses_p", "glasses_p", "mask_p",
           "mouth_open", "phones", "phone_conf", "phone_x", "phone_y", "phone_w", "phone_h"]
          + [f"l{a}{k}" for k in range(68) for a in "xy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--cpu", action="store_true", help="IMSDK's single-threaded CPU runtime (not a baseline)")
    a = ap.parse_args()
    got, size, wall = run(a.video, a.cpu)
    mesh_dec = FaceMesh(os.path.join(ROOT, "models/3dmm"))
    n = 0
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows(got, size, mesh_dec):
            w.writerow(r); n += 1
    print(f"{a.video}: {n} frames at {size[0]}x{size[1]}, pipeline {wall:.2f} s "
          f"({n / wall:.1f} FPS, {'CPU' if a.cpu else 'NPU'}, governor {gov()}) -> {a.out}")
    print(f"YOLOX labels (boxes over all frames): {labels_seen()}")


if __name__ == "__main__":
    main()
