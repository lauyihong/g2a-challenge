#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
for spec in 'baseline PathTracing 64 4 48 --viewport --legacy-images' 'pt16 PathTracing 16 2 12' 'rt RaytracedLighting 64 4 12'; do
  read -r name renderer spp frames warm extra <<< "$spec"
  bash run.sh benchmark_render.py --gpu 1 --tag task2_probe_$name --episodes 000046 --renderer "$renderer" --spp "$spp" --render-frames "$frames" --warmup-frames "$warm" $extra >results/task2_probe_$name.log 2>&1
done
