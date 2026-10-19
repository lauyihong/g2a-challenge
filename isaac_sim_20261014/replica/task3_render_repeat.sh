#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
bash run.sh task3_render_repeat.py --gpu 0 --tag task3_render_repeat_gpu0 > results/task3_render_repeat_gpu0.log 2>&1
bash run.sh task3_render_repeat.py --gpu 1 --tag task3_render_repeat_gpu1 > results/task3_render_repeat_gpu1.log 2>&1
bash run.sh task3_render_repeat.py --gpu 1 --tag task3_render_repeat_gpu1b > results/task3_render_repeat_gpu1b.log 2>&1
