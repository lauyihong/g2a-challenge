#!/bin/bash
set -u
cd /root/autodl-tmp/tower_sim/replica
# The existing GPU1 freshness sequence is independent and must finish first.
while pgrep -f '^/root/autodl-tmp/envs/isaacsim62/bin/python -u check_render_freshness.py' >/dev/null; do sleep 2; done
for spec in 'sync16f2 16 2' 'sync64f2 64 2'; do
 read -r name spp frames <<< "$spec"
 bash run.sh check_render_freshness.py --gpu 1 --tag task2_fresh_$name --spp "$spp" --render-frames "$frames" --warmup-frames 12 --capture-mode sync >results/task2_fresh_$name.log 2>&1
done
bash task2_m4.sh
