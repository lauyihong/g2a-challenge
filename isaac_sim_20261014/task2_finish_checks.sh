#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
while pgrep -f '^bash /root/autodl-tmp/tower_sim/replica/task2_retry.sh' >/dev/null; do sleep 2; done
bash run.sh batch_runner.py --episodes batch_example.json --tag task2_batch_timeout_smoke --workers 1 --gpus 1 --dummy --port 18884 --seconds 1 --episode-timeout-s 900 >results/task2_batch_timeout_retry.log 2>&1
bash run.sh test_task2_contracts.py >results/task2_contracts.json
bash run.sh verify_task2.py >results/task2_verify.log
bash run.sh summarize_task2.py >results/task2_current_summary.json
bash run.sh make_report2.py
