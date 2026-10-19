#!/bin/sh
# usage: run_v5.sh GPU NAME TRAINER [training arguments...]   (E4 / E2b, 2026-10-17)
# TRAINER is comparison_pi05_v5_placeloss.py (E4) or comparison_pi05_v4_place.py (E2b, unchanged E2 trainer).
# Same environment as evaluation/pi05_v4_20261015/run_place.sh; runs from the training root, logs to
# evaluation/pi05_v5_20261017/logs/NAME.log, temporary files under evaluation/pi05_v5_20261017/tmp.
# GPU6/7 serve the models under official evaluation and are never used; the chosen GPU must have no compute process.
GPU=$1; NAME=$2; TRAINER=$3; shift 3
case "$GPU" in 2|3) ;; *) echo "E4/E2b use GPU2 or GPU3 only" >&2; exit 2 ;; esac
case "$TRAINER" in comparison_pi05_v5_placeloss.py|comparison_pi05_v4_place.py) ;; *) echo "unknown trainer" >&2; exit 2 ;; esac
cd /nvme4/tower-challenge-training || exit 1
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") || exit 1
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
  echo "GPU$GPU already has a compute process" >&2; exit 3
fi
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR=/nvme4/tower-challenge-training/evaluation/pi05_v5_20261017/tmp
mkdir -p evaluation/pi05_v5_20261017/logs "$TMPDIR"
exec comparison/vendor/openpi/.venv/bin/python -u "$TRAINER" --name "$NAME" "$@" >> "evaluation/pi05_v5_20261017/logs/$NAME.log" 2>&1
