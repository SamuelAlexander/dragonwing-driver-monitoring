#!/bin/bash
# One staged take, end to end: cue times from the original's audio (Mac), a decoder-friendly
# copy, the board app (annotated MP4, per-frame CSV, alerts), then the evaluation.
#
# usage (on the Mac, board locked): scripts/process_take.sh TAKE.mov CUES_SCHEDULE.csv [NAME]
#   writes results/takes/NAME/{NAME.mp4, NAME_frames.csv, NAME_events.jsonl, cues.csv}
#   and, once labels.csv (refined event starts) exists there, results/eval/NAME.csv
set -euo pipefail
cd "$(dirname "$0")/.."
take=$1; sched=$2; name=${3:-$(basename "${take%.*}")}
out=results/takes/$name; mkdir -p "$out"
PY=.venv/bin/python
"$PY" scripts/find_cues.py "$take" "$sched" "$out/cues.csv"
work=~/Datasets/driver-monitoring/prepped; mkdir -p "$work"
scripts/prep_take.sh "$take" "$work/$name.mp4"
board=projects/dragonwing-driver-monitoring
rsync -a scripts configs models assets iq9075:$board/
scp -q "$work/$name.mp4" "iq9075:$board/test-data/$name.mp4"
ssh iq9075 "cd ~/$board && docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py test-data/$name.mp4 results/takes/$name --name $name 2>&1 | grep -a -E 'ALERT|FPS|YOLOX labels|Error|error:'"
rsync -a "iq9075:$board/results/takes/$name/" "$out/"
if [ -f "$out/labels.csv" ]; then
  "$PY" scripts/evaluate.py "$out/labels.csv" "$out/${name}_events.jsonl" "results/eval/$name.csv"
else
  echo "next: write $out/labels.csv (copy cues.csv, set start_s to the first frame of each event), then rerun evaluate.py"
fi
