#!/bin/bash
set -u
cd /root/autodl-tmp/tower_sim/replica
for spec in 'mass --mass-scale 1.5' 'friction --friction-scale 0.6' 'layout --layout-shift-mm 12 -10 --layout-yaw-deg 8' 'layer --layer-shift-mm 6 --layer-yaw-deg 4 --perturb-seed 23' 'lighting --light-scale 0.7 --light-color 1 0.85 0.7'; do
 read -r name options <<< "$spec"
 bash run.sh benchmark_render.py --gpu 1 --tag task2_m4_$name --episodes 000046 --replay --replay-seconds 2 --render-frames 4 --warmup-frames 12 $options >results/task2_m4_$name.log 2>&1
done
