#!/bin/sh
# usage: run_place.sh GPU NAME [training arguments...]   (E2 placement weighting, 2026-10-15)
# Same environment as evaluation/pi05_v3_20261014/run_train3.sh; runs comparison_pi05_v4_place.py from the training
# root, logs to evaluation/pi05_v4_20261015/logs/NAME.log, temporary files under evaluation/pi05_v4_20261015/tmp.
GPU=$1; NAME=$2; shift 2
case "$GPU" in 7) ;; *) echo "E2 uses GPU7 only" >&2; exit 2 ;; esac
cd /nvme4/tower-challenge-training || exit 1
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR=/nvme4/tower-challenge-training/evaluation/pi05_v4_20261015/tmp
mkdir -p evaluation/pi05_v4_20261015/logs "$TMPDIR"
exec comparison/vendor/openpi/.venv/bin/python -u comparison_pi05_v4_place.py --name "$NAME" "$@" >> "evaluation/pi05_v4_20261015/logs/$NAME.log" 2>&1
