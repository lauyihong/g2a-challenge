#!/bin/bash
set -u
cd /root/autodl-tmp/tower_sim/replica
bash run.sh closed_loop_fast.py --gpu 1 --port 18787 --seconds 3.2 --tag task2_policy_probe --spp 16 --render-frames 2 --warmup-frames 12 >results/task2_policy_probe.log 2>&1
bash run.sh benchmark_render.py --gpu 1 --tag task2_pt16_replay46 --episodes 000046 --replay --spp 16 --render-frames 2 --warmup-frames 12 >results/task2_pt16_replay46.log 2>&1
