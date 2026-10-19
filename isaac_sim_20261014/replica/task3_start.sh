#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
nohup bash run.sh batch_runner.py --episodes task3_s0.json --tag task3_A_v005_s0 --port 18787 --workers 2 --gpus 0,1 --expected-policy-id pi05v2_A_long_s42_20261013.final > results/task3_A_v005_s0_launcher.log 2>&1 < /dev/null &
echo BASELINE_PID=$!
bash run.sh task3_fit.py
