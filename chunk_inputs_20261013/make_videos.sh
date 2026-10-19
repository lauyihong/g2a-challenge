#!/bin/sh
# 2x2 comparison of the four diagnostic rollouts, first 40 s. Order: none | left_center / back_offset | both.
cd "$(dirname "$0")/closed_loop" || exit 1
/usr/local/bin/ffmpeg -hide_banner -loglevel error -y \
  -t 40 -i none/rollout.mp4 -t 40 -i left_center/rollout.mp4 -t 40 -i back_offset/rollout.mp4 -t 40 -i both/rollout.mp4 \
  -filter_complex "[0:v]scale=960:408[a];[1:v]scale=960:408[b];[2:v]scale=960:408[c];[3:v]scale=960:408[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]" \
  -map "[v]" -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart compare_first40s.mp4
ls -la compare_first40s.mp4 none/rollout.mp4 both/rollout.mp4
