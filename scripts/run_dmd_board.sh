#!/usr/bin/env bash
# DMD face-camera videos through dms_frames.py on the IQ-9075 (all models on the NPU), one
# per-frame CSV per session into ~/Datasets/driver-monitoring/dmd/frames/. The CSVs stay in
# ~/Datasets: DMD is CC BY-NC-ND, so only aggregates from them go into the repo. Videos are
# sent to the board one at a time and removed after their run. Hold `board lock iq9075`.
#
# DMD's face videos are H.264 High 4:4:4, which the board's hardware decoder rejects ("missing a
# plug-in"), so each is re-encoded on the Mac to 4:2:0 (libx264 CRF 18, every frame kept, no
# audio) and streamed straight to the board as fragmented MP4: nothing large lands on the Mac.
#
#   scripts/run_dmd_board.sh ~/Datasets/driver-monitoring/dmd/keep/dmd/*/*/s5/*_rgb_face.mp4
set -uo pipefail
exec < /dev/null    # ssh and ffmpeg read stdin: don't let them eat a caller's `while read` list
cd "$(dirname "$0")/.."
B=projects/dragonwing-driver-monitoring
OUT=${DMD_FRAMES:-$HOME/Datasets/driver-monitoring/dmd/frames}; mkdir -p "$OUT"
rsync -a scripts configs models assets iq9075:$B/
ssh iq9075 "cd ~/$B && mkdir -p test-data/dmd results/dmd && (docker start dms21 >/dev/null 2>&1 || ./scripts/start_container.sh >/dev/null); docker ps --format '{{.Names}} {{.Status}}' | grep dms21"
for v in "$@"; do
  stem=$(basename "$v" | sed -E 's/^(g[A-Z]_[0-9]+_s[0-9])_[0-9]{4}-([0-9]{2})-([0-9]{2})T([0-9]{2});([0-9]{2}).*/\1_\2\3T\4\5/')   # gF_23_s2_0308T0921
  if [[ -s "$OUT/${stem}_frames.csv" ]]; then echo "# $stem done already"; continue; fi
  /opt/homebrew/bin/ffmpeg -v error -i "$v" -map 0:v:0 -fps_mode passthrough -c:v libx264 -preset veryfast \
    -crf 18 -pix_fmt yuv420p -an -f mp4 -movflags frag_keyframe+empty_moov - \
    | ssh iq9075 "cat > ~/$B/test-data/dmd/$stem.mp4"
  echo "# $(date +%T) $stem"
  ssh iq9075 "cd ~/$B && docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_frames.py test-data/dmd/$stem.mp4 results/dmd/${stem}_frames.csv 2>&1 | grep -a -E 'frames at|YOLOX labels|Error|error:'; rm -f test-data/dmd/$stem.mp4" | tee "$OUT/${stem}_run.txt"
  scp -q iq9075:$B/results/dmd/${stem}_frames.csv "$OUT/" && ssh iq9075 "rm -f ~/$B/results/dmd/${stem}_frames.csv"
done
ssh iq9075 "cd ~/$B && rm -rf test-data/dmd results/dmd; docker stop dms21 >/dev/null; echo container stopped"
