#!/bin/bash
# The README GIFs from the 4:3 DMD videos (render_dmd_media.py): the whole clip, a two-pass
# palette, the same width and frame rate as before. Run through offload (the palette pass is heavy):
#   offload --local --in media/dmd --out media/dmd -- scripts/make_gifs.sh
set -euo pipefail
cd "$(dirname "$0")/../media/dmd"
FF=${FFMPEG:-/opt/homebrew/bin/ffmpeg}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
gif() {   # name width fps [start seconds]
  local v=$1-4x3.mp4 f="trim=start=${4:-0},setpts=PTS-STARTPTS,fps=$3,scale=$2:-1:flags=lanczos"
  nice -n 10 "$FF" -v error -y -threads 4 -i "$v" -vf "$f,palettegen=max_colors=192:stats_mode=diff" "$TMP/$1.png"
  nice -n 10 "$FF" -v error -y -threads 4 -i "$v" -i "$TMP/$1.png" \
    -lavfi "$f[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" "$1.gif"
  printf "%-16s %5.1f MB\n" "$1.gif" "$(echo "$(stat -f %z "$1.gif") / 1000000" | bc -l)"
}
want=" ${*:-v2 v3 v4 v5 v6} "            # make_gifs.sh v4 v5: only these
case $want in *" v2 "*) gif v2-model 640 10 ;; esac
case $want in *" v3 "*) gif v3-drivers 720 8 ;; esac
case $want in *" v4 "*) gif v4-drowsy 720 10 ;; esac
case $want in *" v5 "*) gif v5-phone 640 8 9.5 ;; esac      # the last 6 s: the bar's end and the alert
case $want in *" v6 "*) gif v6-failures 640 7 ;; esac
