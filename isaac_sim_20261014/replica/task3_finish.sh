#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
while ! grep -q TASK3_COMPARISON_COMPLETE results/task3_next.log; do sleep 5; done
bash run.sh task3_compare.py > results/task3_comparison.log
chosen=$(/root/autodl-tmp/envs/isaacsim62/bin/python -c "import json; print(json.load(open('results/task3_comparison.json'))['selected'])")
if [ "$chosen" = v006 ]; then config=configs/v006_controller_creep.json; else config=configs/v005_response_filter.json; fi
echo "TASK3_MATRIX_START $chosen $(date -u +%FT%TZ)"
bash run.sh task3_matrix.py --config "$config" --tag task3_matrix --reuse-a "task3_A_${chosen}_s0" > results/task3_matrix_launcher.log 2>&1
bash run.sh task3_analyze.py --tag task3_matrix > results/task3_matrix_analysis.log
bash run.sh task3_verify.py
bash run.sh task3_figures.py
bash run.sh task3_report.py
echo TASK3_MATRIX_AND_REPORT_COMPLETE
