#!/bin/bash
# A clip through the driver monitor on the IQ-9075, its alerts over MQTT, every message logged: board_run.sh CLIP.mp4 OUT NAME      (lock the board first)
# CLIP is what prepare.py wrote. Writes OUT/NAME.mp4 (the app's own picture), NAME_frames.csv, NAME_events.jsonl, NAME.log, NAME_mqtt.log. Fails if a frame is lost.
set -euo pipefail
clip=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); mkdir -p "$2"; out=$(cd "$2" && pwd); n=$3; cd "$(dirname "$0")/../.."; b=projects/dragonwing-driver-monitoring
rsync -a --exclude __pycache__ scripts assets configs iq9075:$b/; ssh iq9075 "mkdir -p $b/test-data $b/results/paint"; rsync -a "$clip" "iq9075:$b/test-data/$n.mp4"
ssh iq9075 "cd $b && { timeout 60 mosquitto_sub -h 127.0.0.1 -v -t 'driver/#' > results/paint/${n}_mqtt.log & s=\$!; } ; sleep 1; docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py test-data/$n.mp4 results/paint --name $n --mqtt 127.0.0.1 2>&1 | grep -aE 'ALERT|FPS|YOLOX|rror' ; sleep 1; kill \$s" < /dev/null | tee "$out/$n.log"
rsync -a "iq9075:$b/results/paint/${n}*" "$out/"; want=$(/opt/homebrew/bin/ffprobe -v error -count_frames -select_streams v -show_entries stream=nb_read_frames -of csv=p=0 "$clip"); got=$(($(wc -l < "$out/${n}_frames.csv") - 1))
[ "$got" = "$want" ] || { echo "VOID $n: $got of $want frames"; exit 1; }; echo "$n: all $got frames"; cat "$out/${n}_mqtt.log"
