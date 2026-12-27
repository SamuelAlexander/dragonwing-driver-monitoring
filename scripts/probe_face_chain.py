#!/usr/bin/env python3
"""Probe: face_det_lite -> (facemap_3dmm, face_attrib_net) on the NPU, results into Python.

Runs inside the QIM SDK 2.1 container. Prints the caps and the first buffers of each
branch, then one CSV row per face_attrib_net output: buffer PTS and the dequantized
attribute values. Used to learn the output layout before the real app is written.

usage: probe_face_chain.py VIDEO OUT.jsonl [--cpu]
"""
import csv, sys, time
import numpy as np
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

S = "/home/qimsdk/Downloads/qimsdk_samples"
video, out_csv = sys.argv[1], sys.argv[2]
cpu = "--cpu" in sys.argv
DLG = "" if cpu else ("delegate=external external-delegate-path=libQnnTFLiteDelegate.so "
                      "external-delegate-options=QNNExternalDelegate,backend_type=htp;")

PIPE = f"""
filesrc location={video} ! qtdemux name=dmx dmx.video_0 ! queue ! h264parse ! v4l2h264dec capture-io-mode=dmabuf output-io-mode=dmabuf
 ! video/x-raw,format=NV12 ! queue ! tee name=t1
t1. ! queue ! m1.
t1. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={S}/models/face_det_lite_quantized.tflite {DLG} ! queue
 ! qtimlpostprocess module=qfd results=1 labels={S}/labels/face_detection.json settings="{{\\"confidence\\": 40.0}}"
 ! text/x-raw ! queue ! tee name=td
td. ! queue ! m1.
td. ! queue ! appsink name=det emit-signals=true sync=false async=false
qtimetamux name=m1 ! queue ! tee name=t2
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/facemap_3dmm_quantized.tflite {DLG} ! queue
 ! qtimlpostprocess module=lite-3dmm results=1 settings=/home/qimsdk/dms/configs/facemap_3dmm_settings.json
 ! text/x-raw ! queue ! appsink name=lmk emit-signals=true sync=false async=false
t2. ! queue ! qtimlvconverter mode=roi-batch-cumulative ! queue
 ! qtimltflite model={S}/models/face_attrib_net_quantized.tflite {DLG} ! queue
 ! appsink name=attr emit-signals=true sync=false async=false
"""

rows, counts, shown = [], {"det": 0, "lmk": 0, "attr": 0}, {"det": 0, "lmk": 0, "attr": 0}

def data_of(buf):
    ok, info = buf.map(Gst.MapFlags.READ)
    try:
        return bytes(info.data)
    finally:
        buf.unmap(info)

def on_sample(sink, name):
    try:
        sample = sink.emit("pull-sample")
        buf, caps = sample.get_buffer(), sample.get_caps()
        counts[name] += 1
        raw = data_of(buf)
        if shown[name] < 2:
            shown[name] += 1
            print(f"--- {name} #{counts[name]} pts={buf.pts} size={len(raw)} mems={buf.n_memory()}")
            if shown[name] == 1:
                print(f"caps: {caps.to_string()}")
            if name == "attr":
                print("first bytes:", list(raw[:16]), "... tail:", list(raw[-12:]))
            else:
                print(raw[:1500].decode("utf8", "replace"))
        rows.append((name, buf.pts, raw))
    except Exception as e:  # an exception in a callback stalls the pipeline
        import traceback; traceback.print_exc()
    return Gst.FlowReturn.OK

Gst.init(None)
pipe = Gst.parse_launch(PIPE)
for n in counts:
    pipe.get_by_name(n).connect("new-sample", on_sample, n)
loop = GLib.MainLoop()
bus = pipe.get_bus(); bus.add_signal_watch()
def on_msg(_, m):
    if m.type == Gst.MessageType.EOS: loop.quit()
    elif m.type == Gst.MessageType.ERROR:
        print("ERROR", m.parse_error()); loop.quit()
bus.connect("message", on_msg)
t0 = time.time()
pipe.set_state(Gst.State.PLAYING)
loop.run()
pipe.set_state(Gst.State.NULL)
print(f"done in {time.time() - t0:.2f} s: {counts}")

import json
frames = {}
for name, pts, raw in rows:
    fr = frames.setdefault(pts, {"pts": pts})
    if name == "attr":
        if raw:
            v = np.frombuffer(raw, np.float32)
            fr["attr_n"] = len(v)
            fr["eye"], fr["glasses"], fr["mask"], fr["sunglasses"] = (v[-8:-6].tolist(), v[-6:-4].tolist(),
                                                                       v[-4:-2].tolist(), v[-2:].tolist())
    else:
        fr[name] = raw.rstrip(b"\0").decode("utf8", "replace")
with open(out_csv, "w") as f:
    for pts in sorted(frames):
        f.write(json.dumps(frames[pts]) + "\n")
print(f"wrote {len(frames)} frames to {out_csv}")
