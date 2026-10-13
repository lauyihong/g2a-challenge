#!/bin/bash
set -euo pipefail
R=/nvme4/tower-challenge-training
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
"$R/.venv/bin/python" "$R/check_comparison_interface.py"
"$R/.venv/bin/python" "$R/comparison_evaluate.py" --split validation --runs state_s42 state_long_s42 act_s42 act_s43 act_stateonly_s42 dp_s42 dp_minmax_s42
