#!/usr/bin/env bash
# Every DMD session we evaluate, straight from Vicomtech's archives: the label JSONs go to
# ~/Datasets/driver-monitoring/dmd/keep/ (small), and each face video (s1, s2, s5) is pulled
# out to a temporary file, run through the board by run_dmd_board.sh, and removed. The Mac
# never holds more than one video. Truncated downloads (.crdownload) give their complete
# sessions; the cut one is skipped. Hold `board lock iq9075`.
#
#   scripts/dmd_board_all.sh ~/Datasets/driver-monitoring/dmd/drowsiness/*.tar.gz
set -uo pipefail
cd "$(dirname "$0")/.."
KEEP=$HOME/Datasets/driver-monitoring/dmd/keep
FRAMES=$HOME/Datasets/driver-monitoring/dmd/frames
TMP=${TMPDIR:-/tmp}/dmd_one.$$; mkdir -p "$KEEP" "$FRAMES" "$TMP"
trap 'rm -rf "$TMP"' EXIT
for a in "$@"; do
  echo "## $(date +%T) $(basename "$a")"
  tar -xzf "$a" -C "$KEEP" --include='*_ann_*.json' 2>/dev/null || true
  tar -tzvf "$a" --include='*_rgb_face.mp4' --exclude='*/s3/*' 2>/dev/null \
    | awk '$1 !~ /^d/ {print $5 "\t" $NF}' > "$TMP/list"
  while IFS=$'\t' read -r size path; do
    stem=$(basename "$path" | sed -E 's/^(g[A-Z]_[0-9]+_s[0-9])_[0-9]{4}-([0-9]{2})-([0-9]{2})T([0-9]{2});([0-9]{2}).*/\1_\2\3T\4\5/')   # gF_23_s2_0308T0921
    [[ -s "$FRAMES/${stem}_frames.csv" ]] && { echo "# $stem done already"; continue; }
    [[ -n "${NO_BOARD:-}" ]] || tar -xzf "$a" -C "$TMP" --include="$path" 2>/dev/null || true
    got=$(stat -f %z "$TMP/$path" 2>/dev/null || echo 0)
    if [[ -n "${NO_BOARD:-}" ]]; then
      echo "# $stem needs the board, skipped (NO_BOARD)"
    elif [[ "$got" == "$size" ]]; then
      scripts/run_dmd_board.sh "$TMP/$path" | grep -v '^dms21 Up\|container stopped'
    else
      echo "# $stem cut off in this download ($got of $size bytes), skipped"
    fi
    rm -rf "$TMP/dmd"
  done < "$TMP/list"
done
