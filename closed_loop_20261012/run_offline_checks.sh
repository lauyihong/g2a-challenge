#!/usr/bin/env bash
set -euo pipefail
ROOT=/nvme4/tower-challenge-training
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=0
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
STAMP="$(date -u +%Y%m%dT%H%M%S_%N)"
RESULT="$ROOT/comparison/current_interface/$STAMP"
mkdir -p "$RESULT"
printf '%s\n' "$RESULT" > "$ROOT/closed_loop_20261012/latest_result.txt"
"$ROOT/.venv/bin/python" -u closed_loop_20261012/check_tower_current.py --kind act --output "$RESULT/act"
"$ROOT/comparison/vendor/openpi/.venv/bin/python" -u closed_loop_20261012/check_tower_current.py --kind pi05 --output "$RESULT/pi05"
"$ROOT/.venv/bin/python" closed_loop_20261012/verify_offline_checks.py --results "$RESULT" | tee "$RESULT/cpu_verification.json"
printf 'BOTH_OFFLINE_CHECKS_PASSED: %s\n' "$RESULT"
