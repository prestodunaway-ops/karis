#!/bin/bash
# Final YouTube Short encode (render standard, see RENDER_STANDARD.md).
# Two-pass x264 veryslow, bitrate chosen so the file lands at ~95 MB (GitHub's limit is 100 MB), capped at 45 Mb/s.
# usage: encode_final.sh VIDEO.mp4 MIX.wav CUT_SECONDS OUT.mp4
set -e
V=$(realpath "$1"); A=$(realpath "$2"); CUT=$3; OUT=$(realpath -m "$4")
VB=$(python3 -c "print(int(min(45e6, 95*8e6/$CUT - 192e3 - 1.5e6)))")
P=$(mktemp -d)
cd "$P"
ffmpeg -y -loglevel error -i "$V" -map 0:v -t "$CUT" -c:v libx264 -preset veryslow -tune film -b:v $VB -maxrate $((VB*3/2)) -bufsize $((VB*3)) -r 60 -pix_fmt yuv420p -pass 1 -an -f mp4 /dev/null
ffmpeg -y -loglevel error -i "$V" -i "$A" -map 0:v -map 1:a -t "$CUT" -c:v libx264 -preset veryslow -tune film -b:v $VB -maxrate $((VB*3/2)) -bufsize $((VB*3)) -r 60 -pix_fmt yuv420p -pass 2 \
  -af "afade=t=out:st=$(python3 -c "print($CUT-0.1)"):d=0.1" -c:a aac -b:a 192k -movflags +faststart "$OUT.tmp.mp4"
cd "$OLDPWD"; mv "$OUT.tmp.mp4" "$OUT"; rm -rf "$P"
ls -la "$OUT"
