#!/bin/sh
# F1 launcher (2026-10-20): E1 recipe on demos + D1 generated data via train_d1.py (comparison_pi05_v3.py unmodified).
# Same environment as E6/E1 (precision_20261019/e6/run_e6.sh): training root, openpi venv, triton gemm off.
#
#   run_f1.sh smoke GPU D1_ROOT DEADLINE_UTC        foreground: 3-step scratch run under datagen_20261020/scratch/
#   run_f1.sh train GPU NAME D1_ROOT DEADLINE_UTC   background (nohup, timeout 6 h): comparison/runs/NAME
#
# GPU policy: GPU5 only (user 2026-10-20 ~03:00 UTC: "把5上的官方评测端点关了就好 然后用它开gpu5"; the official
# Task1-3 endpoint on GPU5 was stopped for this).  The GPU must have no compute process and < 1024 MiB in use.
set -u
B=/nvme4/tower-challenge-training
D=$B/evaluation/datagen_20261020
PY=$B/comparison/vendor/openpi/.venv/bin/python

gpu_free() {
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$1") || return 1
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "GPU$1 already has a compute process" >&2; return 3
  fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1") || return 1
  if [ "$USED" -ge 1024 ]; then echo "GPU$1 has $USED MiB in use" >&2; return 3; fi
  return 0
}

gpu_env() {
  export CUDA_VISIBLE_DEVICES=$1 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  export TMPDIR=$D/tmp
  mkdir -p "$D/logs" "$TMPDIR"
}

MODE=${1:-}
case "$MODE" in
  smoke)
    [ $# -eq 4 ] || { echo "usage: run_f1.sh smoke GPU D1_ROOT DEADLINE_UTC" >&2; exit 2; }
    GPU=$2; ROOT_D1=$3; DL=$4
    [ "$GPU" = 5 ] || { echo "F1 runs on GPU5 only (got '$GPU')" >&2; exit 2; }
    gpu_free "$GPU" || exit $?
    gpu_env "$GPU"
    export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
    TAG=smoke_$(date -u +%Y%m%dT%H%M%SZ); LOG=$D/logs/$TAG.log
    cd "$B" || exit 1
    timeout 3600 "$PY" -u "$D/train_d1.py" --name f1smoke --deadline-utc "$DL" --d1-root "$ROOT_D1" --runs-root "$D/scratch/$TAG" --smoke-steps 3 >> "$LOG" 2>&1
    RC=$?; echo "SMOKE_END $(date -u +%FT%TZ) rc=$RC" >> "$LOG"
    rm -rf "$D/scratch/$TAG/runs/f1smoke/checkpoints"
    tail -3 "$LOG"; exit $RC
    ;;
  train)
    [ $# -eq 5 ] || { echo "usage: run_f1.sh train GPU NAME D1_ROOT DEADLINE_UTC" >&2; exit 2; }
    GPU=$2; NAME=$3; ROOT_D1=$4; DL=$5
    [ "$GPU" = 5 ] || { echo "F1 runs on GPU5 only (got '$GPU')" >&2; exit 2; }
    gpu_free "$GPU" || exit $?
    [ ! -e "$B/comparison/runs/$NAME" ] || { echo "run $NAME exists" >&2; exit 2; }
    gpu_env "$GPU"
    cd "$B" || exit 1
    nohup timeout 21600 "$PY" -u "$D/train_d1.py" --name "$NAME" --deadline-utc "$DL" --d1-root "$ROOT_D1" >> "$D/logs/$NAME.log" 2>&1 &
    echo "started F1 $NAME on GPU$GPU pid $! log $D/logs/$NAME.log"
    ;;
  *)
    echo "usage: run_f1.sh smoke GPU D1_ROOT DEADLINE_UTC | train GPU NAME D1_ROOT DEADLINE_UTC" >&2; exit 2 ;;
esac
