#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
while pgrep -f '^bash /root/autodl-tmp/tower_sim/replica/task2_batch_tests.sh' >/dev/null; do sleep 2; done
bash run.sh retry_render_validation.py >results/task2_pt64_separate_driver.log 2>&1
bash run.sh benchmark_render.py --gpu 1 --tag task2_accept_rt --replay --renderer RaytracedLighting --spp 64 --render-frames 2 --warmup-frames 12 --capture-mode sync >results/task2_accept_rt.log 2>&1
bash run.sh verify_task2.py >results/task2_verify.log 2>&1
