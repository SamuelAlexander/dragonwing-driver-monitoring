#!/usr/bin/env python3
"""Invoke-only latency of the four models: 8-thread CPU (XNNPACK) against the NPU.

The series method: 5 warm-up runs, 50 timed runs, mean, p50 and p90 in milliseconds, one
row per model and backend appended to the CSV. The first NPU inference in a process
prepares the graph; it is timed on its own and kept out of the numbers.

Run on the board host (LiteRT + the QNN TFLite delegate from the QAIRT packages), with
the CPU governor pinned:
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    python3 scripts/bench_models.py --csv results/bench/bench_log.csv
    echo schedutil   | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
"""
from __future__ import annotations

import argparse, csv, datetime, os, platform, statistics, time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

QNN_DELEGATE = "/usr/lib/libQnnTFLiteDelegate.so"
MODELS = ["face_det_lite", "facemap_3dmm", "face_attrib_net", "yolox"]


def interp(path, backend, threads, perf_mode):
    if backend == "cpu":
        return Interpreter(model_path=path, num_threads=threads)
    opts = {"backend_type": "htp"}
    if perf_mode is not None:
        opts["htp_performance_mode"] = str(perf_mode)
    return Interpreter(model_path=path, experimental_delegates=[load_delegate(QNN_DELEGATE, options=opts)])


def bench(path, backend, threads=8, perf_mode=None, warmup=5, runs=50):
    it = interp(path, backend, threads, perf_mode)
    it.allocate_tensors()
    d = it.get_input_details()[0]
    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, size=d["shape"], dtype=np.uint8).astype(d["dtype"])
    it.set_tensor(d["index"], x)
    t0 = time.perf_counter(); it.invoke(); first = (time.perf_counter() - t0) * 1000
    for _ in range(warmup):
        it.invoke()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); it.invoke(); ts.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(ts, n=10)
    return {"first_ms": round(first, 1), "mean_ms": round(statistics.mean(ts), 3),
            "p50_ms": round(statistics.median(ts), 3), "p90_ms": round(q[8], 3), "runs": runs}


def governor():
    try:
        return open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.expanduser("~/Downloads/qimsdk_samples/models"))
    ap.add_argument("--csv", default="results/bench/bench_log.csv")
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    new = not os.path.exists(a.csv)
    gov = governor()
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "host", "governor", "model", "backend", "threads", "htp_perf_mode",
                        "first_ms", "mean_ms", "p50_ms", "p90_ms", "runs"])
        for name in MODELS:
            path = os.path.join(a.models, f"{name}_quantized.tflite")
            for backend, threads, pm in (("cpu", 8, None), ("npu", None, None), ("npu", None, 1)):
                r = bench(path, backend, threads or 8, pm, runs=a.runs)
                row = [datetime.datetime.now().isoformat(timespec="seconds"), platform.node(), gov, name,
                       backend, threads or "", "default" if backend == "npu" and pm is None else (pm or ""),
                       r["first_ms"], r["mean_ms"], r["p50_ms"], r["p90_ms"], r["runs"]]
                w.writerow(row); f.flush()
                print(f"{name:16s} {backend}{'' if pm is None else ' perf=' + str(pm):8s} "
                      f"mean {r['mean_ms']:7.2f} ms  p50 {r['p50_ms']:7.2f}  p90 {r['p90_ms']:7.2f}  "
                      f"(first {r['first_ms']:.0f} ms)", flush=True)


if __name__ == "__main__":
    main()
