#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
while pgrep -f '^bash /root/autodl-tmp/tower_sim/replica/task2_sync.sh' >/dev/null; do sleep 2; done
bash run.sh benchmark_render.py --gpu 1 --tag task2_accept_pt16 --replay --spp 16 --render-frames 2 --warmup-frames 12 --capture-mode sync >results/task2_accept_pt16.log 2>&1
bash run.sh closed_loop_fast.py --gpu 1 --tag task2_A_210_fast --port 18787 --seconds 210 --seed 0 --spp 16 --render-frames 2 --warmup-frames 12 --capture-mode sync >results/task2_A_210_fast.log 2>&1
bash run.sh benchmark_render.py --gpu 1 --tag task2_accept_pt64 --replay --spp 64 --render-frames 2 --warmup-frames 12 --capture-mode sync >results/task2_accept_pt64.log 2>&1
bash run.sh benchmark_render.py --gpu 1 --tag task2_accept_rt --replay --renderer RaytracedLighting --spp 64 --render-frames 2 --warmup-frames 12 --capture-mode sync >results/task2_accept_rt.log 2>&1
