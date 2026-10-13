#!/bin/bash
set -euo pipefail
R=/nvme4/tower-challenge-training
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
while systemctl is-active --quiet tower-compare-dp-minmax-s42; do sleep 5; done
test -f "$R/comparison/runs/dp_minmax_s42/complete.json"
"$R/.venv/bin/python" "$R/comparison_run.py" --method act --steps 4000 --name act_stateonly_s42 --seed 42 --zero-vision
"$R/.venv/bin/python" "$R/comparison_run.py" --method act --steps 4000 --name act_s43 --seed 43
"$R/.venv/bin/python" "$R/comparison_run.py" --method state --steps 12000 --name state_long_s42 --seed 42 --patience 6
