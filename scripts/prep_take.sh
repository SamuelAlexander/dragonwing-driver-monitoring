#!/bin/bash
# Normalise a recording for the IQ-9075's hardware decoder: H.264 High, 8-bit 4:2:0,
# BT.709 tags, no audio, same frame rate and size. v4l2h264dec refuses 10-bit or 4:2:2
# streams, and also refuses an 8-bit stream whose colour transfer is tagged smpte240m
# (or HLG, from an iPhone with HDR Video on): the caps never link and qtdemux reports
# "not-linked". setparams rewrites the tags; -color_trc alone does not.
# usage: prep_take.sh IN OUT.mp4
set -euo pipefail
# Prefer the arm64 Homebrew build: /usr/local (x86) comes first on PATH and hangs when Rosetta stalls.
BIN=/opt/homebrew/bin; [ -x $BIN/ffmpeg ] || BIN=$(dirname "$(command -v ffmpeg)")
"$BIN/ffmpeg" -v error -y -i "$1" -an \
  -vf "format=yuv420p,setparams=color_trc=bt709:color_primaries=bt709:colorspace=bt709:range=tv" \
  -c:v libx264 -profile:v high -crf 18 -preset fast -movflags +faststart "$2"
"$BIN/ffprobe" -v error -select_streams v:0 -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,color_transfer -of csv=p=0 "$2"
