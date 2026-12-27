#!/bin/bash
# M7 on the board, run from the Mac with the board locked: per-model CPU vs NPU, then the
# full pipeline (decode, 4 models, Python, overlay, encode) 3 times on one core, then 3
# times with YOLOX on the second core (one process at a time), all with the governor
# pinned; the governor goes back to schedutil on exit. Then the IMSDK CPU-runtime output
# diff (slow).
# Logs: results/bench/ on the Mac. Exit 3 means the board reset or vanished: stop, unlock,
# report (it hard-reset on 2026-12-09 when another project started streams on both cores).
set -euo pipefail
cd "$(dirname "$0")/.."
B=projects/dragonwing-driver-monitoring
CLIP=${CLIP:-test-data/sample03_420.mp4}
mkdir -p results/bench
M=results/bench/models.txt P=results/bench/pipeline.txt D=results/bench/diff.txt

BOOT=$(ssh -o ConnectTimeout=10 iq9075 cat /proc/sys/kernel/random/boot_id)
alive() {   # stop at the first sign of a reset: ssh fails or the boot id changed
  local now
  now=$(ssh -o ConnectTimeout=10 iq9075 cat /proc/sys/kernel/random/boot_id 2>/dev/null || true)
  if [ "$now" != "$BOOT" ]; then
    echo "$(date -u +%FT%TZ) BOARD RESET or unreachable after: $1 (boot id $BOOT -> ${now:-none})" | tee -a results/bench/RESET.txt
    trap - EXIT
    exit 3
  fi
}

rsync -a scripts configs models assets iq9075:$B/
ssh iq9075 "cd ~/$B && (docker start dms21 >/dev/null 2>&1 || ./scripts/start_container.sh >/dev/null); mkdir -p results/bench"
ssh iq9075 'echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c'
trap "ssh iq9075 'echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'" EXIT

echo "# $(date -u +%FT%TZ) per-model invoke latency, host LiteRT + QNN delegate (libqnn1 $(ssh iq9075 "dpkg-query -W -f='\${Version}' libqnn1"))" | tee $M
echo "# cmd: ~/projects/dragonwing-gaze-attention/venv/bin/python scripts/bench_models.py --csv results/bench/bench_log.csv" | tee -a $M
ssh iq9075 "cd ~/$B && ~/projects/dragonwing-gaze-attention/venv/bin/python scripts/bench_models.py --csv results/bench/bench_log.csv 2>&1 | grep -v -E 'INFO|VERBOSE|WARNING'" | tee -a $M || true
alive "per-model benchmark"

echo "# $(date -u +%FT%TZ) full pipeline on $CLIP, governor performance, QIM SDK 2.1 container" | tee $P
for mode in one-core split-cores; do
  flag=""; [ $mode = split-cores ] && flag=--split-cores
  for r in 1 2 3; do
    echo "# cmd: python3 scripts/dms_app.py $CLIP results/bench/pipe --name ${mode}_$r $flag" | tee -a $P
    ssh iq9075 "cd ~/$B && docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py $CLIP results/bench/pipe --name ${mode}_$r $flag 2>&1 | grep -a 'FPS end to end'" | tee -a $P || true
    alive "pipeline $mode run $r"
  done
done

if [ "${CPU_DIFF:-1}" = 1 ]; then
  echo "# $(date -u +%FT%TZ) IMSDK runtime=cpu (single-threaded, output comparison only) vs NPU on test-data/sample03_6s.mp4" | tee $D
  for m in npu cpu; do f=""; [ $m = cpu ] && f=--cpu
    ssh iq9075 "cd ~/$B && docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_frames.py test-data/sample03_6s.mp4 results/bench/diff_$m.csv $f 2>&1 | grep -a FPS" | tee -a $D || true
    alive "diff run $m"
  done
fi
rsync -a --exclude 'pipe/*.mp4' iq9075:$B/results/bench/ results/bench/
ssh iq9075 "docker stop dms21 >/dev/null; echo container stopped"
