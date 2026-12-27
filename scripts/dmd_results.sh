#!/usr/bin/env bash
# Every DMD number in the README, from the board's per-frame CSVs (run_dmd_board.sh)
# and DMD's labels: dev split, held-out drivers with the shipped and the
# tuned thresholds, the pitch-gate sweep, then the charts.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TUNED="eye_grace_s=0.2 sunglasses_on_s=3.0 eye_pitch_gate_up_deg=20"
$PY scripts/eval_dmd_all.py --only '^gA_' --set $TUNED -o results/dmd/dev | tail -6
$PY scripts/eval_dmd_all.py --only '^(?!gA_)' -o results/dmd/shipped | tail -6
$PY scripts/eval_dmd_all.py --only '^(?!gA_)' --set $TUNED -o results/dmd/tuned | tail -6
$PY scripts/dmd_count_alerts.py
$PY scripts/dmd_sweep.py
$PY scripts/dmd_audit.py
$PY scripts/render_dmd_charts.py
