# Benchmarks (M7), 2026-12-09

Board: Dragonwing IQ-9075 EVK, Ubuntu 24.04, CPU governor `performance` on all 8 cores
for every run (reset to `schedutil` afterwards). Command for everything here:
`scripts/bench_board.sh` (run from the Mac with the board locked). Raw logs: `models.txt`,
`pipeline.txt`, `diff.txt`, `bench_log.csv`.

## Per model, invoke only

Host LiteRT (`ai-edge-litert` 2.1.6) with the QNN TFLite delegate from QAIRT 2.46
(`libqnn1 2.46.0-0ubuntu1~bpo24.04.1`), the w8a8 models from Qualcomm's IMSDK samples,
random input of the model's shape, 5 warm-up runs, 50 timed runs. CPU is XNNPACK with 8
threads. "NPU default" is the delegate's default `htp_performance_mode`; "NPU mode 1"
sets it to `"1"`. Milliseconds:

| Model | Input | CPU 8 threads, mean | NPU default, mean (p90) | NPU mode 1, mean (p90) |
|---|---|---|---|---|
| face_det_lite | 480x640x1 | 6.13 | 1.77 (2.67) | 0.60 (0.60) |
| facemap_3dmm | 128x128x3 | 1.05 | 0.60 (0.92) | 0.26 (0.29) |
| face_attrib_net | 128x128x3 | 39.38 | 1.65 (2.51) | 0.57 (0.58) |
| yolox | 640x640x3 | 39.70 | 5.13 (6.03) | 3.10 (3.12) |
| **All four, per frame** | | **86.26** | **9.15** | **4.52** |

On the CPU the four models alone cap the app at about 11.6 frames a second (1000 / 86.26);
on the NPU at its default clock at about 109, and in mode 1 at about 221. face_attrib_net
gains most (39.38 to 1.65 ms, 24x); facemap_3dmm is so small that the CPU is within 2x.
The first NPU inference (graph preparation) took 1-8 ms with these w8a8 files and is not in
the means.

## Full pipeline, end to end

`scripts/dms_app.py` inside the QIM SDK 2.1 container (its own QAIRT): hardware decode,
the four models on the NPU through IMSDK, Python joining the outputs and running the
driver-state rules, the overlay layer drawn in Python and blended by `qtivcomposer` on the
GPU, hardware H.264 encode to MP4. Input: the gaze guide's desk recording re-encoded to
8-bit 4:2:0 (`test-data/sample03_420.mp4`, 1920x1080, 24 FPS, 3,201 frames, 133 s). FPS is
frames divided by wall time from PLAYING to EOS, file in, so it is not capped by the
source frame rate.

| Run | One NPU core | YOLOX on the second core (`--split-cores`) |
|---|---|---|
| 1 | 129.3 FPS | 130.4 FPS |
| 2 | 129.8 FPS | 128.4 FPS |
| 3 | 129.3 FPS | 128.3 FPS |
| Mean | 129.5 FPS | 129.0 FPS |

Splitting the NPU work over both cores changes nothing: the NPU is not the limit at
about 9 ms of model time per frame. The Python overlay took 3.5-3.7 ms a frame. All six
runs raised the same 8 alerts at the same media times (identical `*_events.jsonl`), so
the pipeline is deterministic run to run. A 1080p30 camera needs 30 FPS: the app has
about 4x headroom.

## NPU against CPU, same pipeline

IMSDK's own `runtime=cpu` path (single-threaded, 0.2 FPS: not a baseline, only a
reference) against the NPU on a 6 s excerpt (`test-data/sample03_6s.mp4`, 144 frames),
compared with `scripts/compare_backends.py` (`diff_compare.txt`):

- face found on 144/144 frames by both; face box differs by 1.8 px on average (p90 6.6 px,
  max 22.7 px)
- head pose differs by 0.8 degrees pitch and 0.6 yaw on average; the largest difference is
  one quantization step (5.3 degrees)
- landmarks differ by 5.1 px on average (p90 10.1 px): the box moves, the 128x128 crop
  moves, the landmarks move, the same chain effect the gaze guide measured
- eye-closed probability differs by 0.068 on average; the eye state (p > 0.5) differs on 11
  of 144 frames, all with both values between 0.30 and 0.74

The clip shows me reading at a desk with lowered lids, the ambiguous case. Replayed with a 2 s calibration taken on that downward pose, the CPU run fires
one microsleep and the NPU run none. With the app's real setup (10 s calibration looking
at the road, eye closure counted only with the head level) neither would count these
frames. Eye states near 0.5 are where backends disagree, so the rules smooth the score before
they time it.

## Looking down reads as closed

In the whole desk recording (3,201 frames, run `one-core_1`; its per-frame CSV isn't in the repo), 1,041 frames
have the head more than 8° below the neutral pose of the first 10 s, because I was reading. In 89% of them
face_attrib_net scores the eyes as closed (above 0.5), with a median score of 0.90. That is why closed eyes count
only with the head level.
