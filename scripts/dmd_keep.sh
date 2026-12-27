#!/usr/bin/env bash
# Pull the files this project uses out of one DMD archive: the face-camera RGB video of the
# sessions we evaluate (s1 driving, s2 distraction, s5 drowsiness) and every annotation JSON.
# Body, hands and mosaic videos and the s3 face video stay in the archive.
#
#   scripts/dmd_keep.sh ~/Datasets/driver-monitoring/dmd/drowsiness/dmd-dataset-drowsiness-gA-1.tar.gz
#
# Writes under ~/Datasets/driver-monitoring/dmd/keep/ (the archive's own dmd/gX/N/sK/ layout)
# and appends the archive's name to keep/EXTRACTED.txt once every wanted file is complete, so
# the archive can then be moved off this Mac. Refuses to start without room for the files plus
# 1 GB. A truncated download (.crdownload) gives its complete files; the cut one is removed.
set -euo pipefail
ARCH="$1"
DEST="${DMD_KEEP:-$HOME/Datasets/driver-monitoring/dmd/keep}"
mkdir -p "$DEST"
PAT=(--include='*_rgb_face.mp4' --include='*_ann_*.json' --exclude='*/s3/*_rgb_face.mp4')

LIST=$(tar -tzvf "$ARCH" "${PAT[@]}" 2>/dev/null | awk '$1 !~ /^d/ {print $5 "\t" $NF}' || true)
NEED=$(printf '%s\n' "$LIST" | awk -F'\t' '{s+=$1} END {print s+0}')
FREE=$(( $(df -k "$DEST" | awk 'NR==2 {print $4}') * 1024 ))
if (( FREE < NEED + 1000000000 )); then
  echo "not enough room: need $((NEED/1000000)) MB + 1 GB, free $((FREE/1000000)) MB" >&2
  exit 2
fi
tar -xzf "$ARCH" -C "$DEST" "${PAT[@]}" 2>/dev/null || true

BAD=0
while IFS=$'\t' read -r size path; do
  [[ -z "$path" ]] && continue
  got=$(stat -f %z "$DEST/$path" 2>/dev/null || echo 0)
  if [[ "$got" != "$size" ]]; then
    echo "incomplete, removed: $path ($got of $size bytes)" >&2
    rm -f "$DEST/$path"; BAD=1
  fi
done <<< "$LIST"
echo "$(basename "$ARCH")	$(printf '%s\n' "$LIST" | grep -c .) files	$((NEED/1000000)) MB	$([[ $BAD == 0 ]] && echo complete || echo partial)" >> "$DEST/EXTRACTED.txt"
tail -1 "$DEST/EXTRACTED.txt"
