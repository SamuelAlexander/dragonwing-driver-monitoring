#!/usr/bin/env python3
"""Driver monitor on the IQ-9075: video file in, annotated MP4 + alerts + per-frame CSV out.

Runs inside the QIM SDK 2.1 container. The models run as in dms_frames.py (all on the
NPU); this adds the decision and the picture:

  ... qtimetamux -> tee -+-> face crops -> facemap_3dmm, face_attrib_net -> appsink -+
                         +-> full frame -> YOLOX -> yolov8 post-process -> appsink ---+-> Python
                         +-> queue -----------------------> qtivcomposer sink_0          |
                             appsrc (BGRA layer) <---- driver_state + hud.py <-----------+
                             -> videoconvert -> qtivcomposer sink_1 -> v4l2h264enc -> MP4

Python joins the four branch outputs of each frame by timestamp, updates the driver
state on the media clock, renders a transparent overlay layer and pushes exactly one
layer per frame; qtivcomposer blends it onto the video on the GPU.

usage: dms_app.py VIDEO OUT_DIR [--name NAME] [--mqtt HOST]
  writes OUT_DIR/NAME.mp4, NAME_frames.csv, NAME_events.jsonl
  --mqtt sends each alert, and nothing else, to the topic driver/alert as {"t", "alert", "text"}
"""
from __future__ import annotations

import argparse, csv, dataclasses, json, os, sys, threading, time, traceback

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstPbutils", "1.0")
from gi.repository import Gst, GstPbutils, GLib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dms_frames import FIELDS, QNN, ROOT, S, frame_row, labels_seen
from driver_state import Config, DriverMonitor
from facemesh import FaceMesh
from hud import BANNER, Hud, clock_text
from replay import signals
from scene import scene

def gov() -> str:
    try:
        return open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        return "unknown"


BRANCHES = ("det", "mesh", "attr", "obj")


def build(video: str, out_mp4: str, W: int, H: int, fps: str, split_cores: bool = False) -> str:
    # --split-cores: YOLOX on the second NPU core (htp_device_id=1), the face models on the
    # first. People-analytics measured htp_device_id working through IMSDK (2026-12-09).
    qnn_obj = QNN.replace("backend_type=htp;", "backend_type=htp,htp_device_id=(string)1;") if split_cores else QNN
    return f"""
filesrc location={video} ! qtdemux name=dmx dmx.video_0 ! queue ! h264parse
 ! v4l2h264dec capture-io-mode=dmabuf output-io-mode=dmabuf ! video/x-raw,format=NV12 ! queue ! tee name=t1
t1. ! queue ! m1.
t1. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={S}/models/face_det_lite_quantized.tflite {QNN} ! queue
 ! qtimlpostprocess module=qfd results=1 labels={S}/labels/face_detection.json settings="{{\\"confidence\\": 40.0}}"
 ! text/x-raw ! queue ! tee name=td
td. ! queue ! m1.
td. ! queue ! appsink name=det emit-signals=true sync=false async=false max-buffers=0
qtimetamux name=m1 ! queue ! tee name=t2
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/facemap_3dmm_quantized.tflite {QNN} ! queue
 ! appsink name=mesh emit-signals=true sync=false async=false max-buffers=0
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/face_attrib_net_quantized.tflite {QNN} ! queue
 ! appsink name=attr emit-signals=true sync=false async=false max-buffers=0
t2. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={S}/models/yolox_quantized.tflite {qnn_obj} ! queue
 ! qtimlpostprocess module=yolov8 results=20 labels={S}/labels/yolox.json settings="{{\\"confidence\\": 20.0}}"
 ! text/x-raw ! queue ! appsink name=obj emit-signals=true sync=false async=false max-buffers=0
t2. ! queue ! mix.
appsrc name=layer is-live=false format=time block=true stream-type=0
 caps="video/x-raw,format=BGRA,width={W},height={H},framerate={fps}"
 ! videoconvert n-threads=4 ! video/x-raw,format=RGBA ! queue ! mix.
qtivcomposer name=mix ! video/x-raw,format=NV12 ! queue
 ! v4l2h264enc capture-io-mode=dmabuf output-io-mode=dmabuf-import ! h264parse ! mp4mux
 ! filesink location={out_mp4} async=false
"""


class Joiner:
    """Collects the four branch outputs per frame; when a frame is complete (in order),
    runs the logic, writes the CSV row and pushes that frame's overlay layer."""

    def __init__(self, appsrc, size, out_prefix, bus=None):
        self.appsrc, self.size, self.bus = appsrc, size, bus
        self.lock = threading.Lock()
        self.pending: dict[int, dict] = {}
        self.cfg = Config()
        self.monitor = DriverMonitor(self.cfg)
        self.mesh = FaceMesh(os.path.join(ROOT, "models/3dmm"))
        self.hud = Hud(size[0], size[1], brand_mark=True)
        self.csv_f = open(out_prefix + "_frames.csv", "w", newline="")
        self.csv = csv.DictWriter(self.csv_f, fieldnames=FIELDS, extrasaction="ignore")
        self.csv.writeheader()
        self.n = 0
        self.n_events = 0
        self.ev_f = open(out_prefix + "_events.jsonl", "w")
        self.render_ms = 0.0

    def add(self, name, pts, data, duration):
        with self.lock:
            self.pending.setdefault(pts, {})[name] = data
            self.pending[pts].setdefault("_dur", duration)
            while self.pending:
                first = min(self.pending)
                g = self.pending[first]
                if not all(b in g for b in BRANCHES):
                    break
                del self.pending[first]
                self._frame(first, g)

    def _frame(self, pts, g):
        try:
            row = frame_row(self.n, pts, g, self.size, self.mesh)
            self.csv.writerow(row)
            row_s = {k: ("" if v is None else str(v)) for k, v in row.items()}
            st = self.monitor.update(signals(row_s))
            for e in self.monitor.events[self.n_events:]:
                self.ev_f.write(json.dumps(dataclasses.asdict(e)) + "\n")
                print(f"{e.t:8.2f} s  ALERT {e.kind}", flush=True)
                if self.bus:
                    self.bus.publish("driver/alert", json.dumps({"t": round(e.t, 3), "alert": e.kind,
                                     "text": BANNER.get(e.kind, "Eyes not visible")}), qos=1)
            self.n_events = len(self.monitor.events)
            t0 = time.perf_counter()
            sc = scene(row_s, st, self.cfg)
            sc["clock"] = clock_text(st.t)
            layer = self.hud.render(sc).tobytes()
            self.render_ms += (time.perf_counter() - t0) * 1000
        except Exception:
            traceback.print_exc()   # never stall the composer: push an empty layer
            layer = bytes(self.size[0] * self.size[1] * 4)
        buf = Gst.Buffer.new_wrapped(layer)
        buf.pts, buf.duration = pts, g["_dur"]
        self.appsrc.emit("push-buffer", buf)
        self.n += 1

    def close(self):
        self.csv_f.close(); self.ev_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("outdir")
    ap.add_argument("--name")
    ap.add_argument("--split-cores", action="store_true", help="YOLOX on NPU core 1, face models on core 0")
    ap.add_argument("--mqtt", metavar="HOST", help="send each alert to this MQTT broker, topic driver/alert")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    name = a.name or os.path.splitext(os.path.basename(a.video))[0]
    prefix = os.path.join(a.outdir, name)

    Gst.init(None)
    info = GstPbutils.Discoverer.new(10 * Gst.SECOND).discover_uri("file://" + os.path.abspath(a.video))
    vs = info.get_video_streams()[0]
    W, H = vs.get_width(), vs.get_height()
    fps = f"{vs.get_framerate_num()}/{vs.get_framerate_denom()}"
    pipe = Gst.parse_launch(build(os.path.abspath(a.video), prefix + ".mp4", W, H, fps, a.split_cores))
    bus_out = None
    if a.mqtt:
        import paho.mqtt.client as mqtt
        bus_out = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        bus_out.connect(a.mqtt); bus_out.loop_start()
    joiner = Joiner(pipe.get_by_name("layer"), (W, H, 0), prefix, bus_out)

    def on_sample(sink, bname):
        try:
            buf = sink.emit("pull-sample").get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            data = bytes(m.data) if ok else b""
            if ok:
                buf.unmap(m)
            joiner.add(bname, buf.pts, data, buf.duration)
        except Exception:
            traceback.print_exc()
        return Gst.FlowReturn.OK

    for b in BRANCHES:
        pipe.get_by_name(b).connect("new-sample", on_sample, b)

    # End the layer stream once every branch has ended (all frames are pushed by then),
    # so the composer and the muxer can finish the file.
    eos = set()
    def on_eos_probe(pad, info, bname):
        if info.get_event().type == Gst.EventType.EOS:
            eos.add(bname)
            if eos == set(BRANCHES):
                pipe.get_by_name("layer").emit("end-of-stream")
        return Gst.PadProbeReturn.OK
    for b in BRANCHES:
        pipe.get_by_name(b).get_static_pad("sink").add_probe(
            Gst.PadProbeType.EVENT_DOWNSTREAM, on_eos_probe, b)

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
    joiner.close()
    if bus_out:
        time.sleep(0.5); bus_out.disconnect(); bus_out.loop_stop()   # the last message still goes out
    if err:
        sys.exit("pipeline error: " + err[0])
    n = joiner.n
    print(f"{a.video}: {n} frames, {wall:.2f} s, {n / wall:.1f} FPS end to end (governor {gov()}), "
          f"overlay render {joiner.render_ms / max(n, 1):.1f} ms/frame, {joiner.n_events} alerts -> {prefix}.mp4")
    print(f"YOLOX labels (boxes over all frames): {labels_seen()}")


if __name__ == "__main__":
    main()
