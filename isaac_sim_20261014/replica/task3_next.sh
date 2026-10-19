#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
# Wait only for these Task3 outputs. Do not touch other project processes.
while ! grep -q 'Simulation App Shutting Down' results/task3_expert_v006.log; do sleep 5; done
bash run.sh task3_freeze.py > results/task3_freeze.log
while true; do
 if /root/autodl-tmp/envs/isaacsim62/bin/python -c "import json; s=json.load(open('results/task3_A_v005_s0/aggregate.json')); assert s['completed_210s']==7" 2>/dev/null; then break; fi
 sleep 5
done
bash run.sh task3_analyze.py --tag task3_A_v005_s0 > results/task3_A_v005_analysis.log
bash run.sh batch_task3.py --config configs/v006_controller_creep.json --episodes task3_s0.json --tag task3_A_v006_s0 --port 18787 --workers 2 --gpus 0,1 --expected-policy-id pi05v2_A_long_s42_20261013.final > results/task3_A_v006_s0_launcher.log 2>&1
bash run.sh task3_analyze.py --tag task3_A_v006_s0 > results/task3_A_v006_analysis.log
echo TASK3_COMPARISON_COMPLETE
