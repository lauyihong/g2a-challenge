#!/bin/sh
# usage: run_train.sh GPU NAME [comparison_pi05_v2.py arguments...]
GPU=$1; NAME=$2; shift 2
cd /nvme4/tower-challenge-training || exit 1
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p evaluation/pi05_v2_20261013/logs
exec comparison/vendor/openpi/.venv/bin/python -u comparison_pi05_v2.py --name "$NAME" "$@" >> "evaluation/pi05_v2_20261013/logs/$NAME.log" 2>&1
