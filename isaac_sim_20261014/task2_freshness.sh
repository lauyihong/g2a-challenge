#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
for spec in 'pt16f2 16 2' 'pt64f4 64 4' 'pt64f8 64 8'; do
 read -r name spp frames <<< "$spec"
 bash run.sh check_render_freshness.py --gpu 1 --tag task2_fresh_$name --spp "$spp" --render-frames "$frames" >results/task2_fresh_$name.log 2>&1
done
