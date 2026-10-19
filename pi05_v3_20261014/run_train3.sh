#!/bin/sh
# usage: run_train3.sh SCRIPT GPU NAME [training arguments...]   (round 3, 2026-10-14; SCRIPT lives in the training root)
SCRIPT=$1; GPU=$2; NAME=$3; shift 3
cd /nvme4/tower-challenge-training || exit 1
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p evaluation/pi05_v3_20261014/logs
exec comparison/vendor/openpi/.venv/bin/python -u "$SCRIPT" --name "$NAME" "$@" >> "evaluation/pi05_v3_20261014/logs/$NAME.log" 2>&1
