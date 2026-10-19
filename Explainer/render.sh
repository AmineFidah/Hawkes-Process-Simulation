#!/usr/bin/env bash
# Render all four acts and stitch them into one video.
set -e
Q=${1:-h}   # l = 480p15 (fast preview), h = 1080p60
for S in SlotRule ManyTrials DeltaToZero WaitingTime; do
  manim -q$Q poisson_coins.py "$S"
done
DIR=$(ls -d media/videos/poisson_coins/* | head -1)
printf "file '%s'\n" "$PWD/$DIR"/{SlotRule,ManyTrials,DeltaToZero,WaitingTime}.mp4 > parts.txt
ffmpeg -y -f concat -safe 0 -i parts.txt -c copy poisson_from_coins.mp4
echo "wrote poisson_from_coins.mp4"
