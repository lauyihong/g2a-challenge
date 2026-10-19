#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
bash run.sh batch_task3.py --config configs/v006_controller_creep.json --episodes task3_s0.json --tag task3_A_v006_s0 --port 18787 --workers 2 --gpus 0,1 --expected-policy-id pi05v2_A_long_s42_20261013.final > results/task3_A_v006_s0_resume.log 2>&1
bash run.sh task3_analyze.py --tag task3_A_v006_s0 > results/task3_A_v006_analysis.log
echo TASK3_COMPARISON_COMPLETE >> results/task3_next.log
