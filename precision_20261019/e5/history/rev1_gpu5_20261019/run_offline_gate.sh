#!/bin/bash
# E5 offline gate (2026-10-19). Run detached:  nohup bash run_offline_gate.sh [RUN] [CHECKPOINT] [TAG] > logs/gate.out 2>&1 &
# Stage 1 (GPU5 only, exclusive GPU5 lock, <= 2 h timeout): e5_offline_dump.py -> offline/e5_dump_<RUN>__<CK>.npz (+ .sha256.json)
# Stage 2 (CPU, simulation venv, after the lock is released): e5_offline_fk.py -> offline/<TAG>_results.json / _summary.md
# Never uses GPU0-4 or GPU6/7; checks GPU5 has >= 25 GiB free after taking the lock.
set -u -o pipefail
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
LOCK=$B/evaluation/precision_20261019/gpu5.lock
PY=$B/comparison/vendor/openpi/.venv/bin/python
SIMPY=$B/evaluation/simulation/.venv/bin/python
RUN=${1:-pi05v3_G_events_s42_cont7500_lr5e6_20261015}
CK=${2:-final}
TAG=${3:-e5_gate_${RUN}__${CK}}
EXTRA=${E5_DUMP_ARGS:-}
DUMP=$D/offline/e5_dump_${RUN}__${CK}${E5_DUMP_SUFFIX:-}.npz
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TMPDIR=$D/tmp
mkdir -p "$D/offline" "$D/logs" "$D/tmp"
cd "$B" || exit 1
if [ "${4:-}" = --gpu-stage ]; then
  echo "LOCK_ACQUIRED $(date -u +%FT%TZ)"
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5)
  [ "$FREE" -ge 25600 ] || { echo "GPU5 free ${FREE} MiB < 25 GiB; abort"; exit 3; }
  export CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  T0=$(date +%s)
  timeout 7200 $PY -u "$D/e5_offline_dump.py" --run "$RUN" --checkpoint "$CK" --out "$DUMP" $EXTRA
  rc=$?
  echo "GPU_STAGE_DONE rc=$rc gpu_seconds=$(( $(date +%s) - T0 )) $(date -u +%FT%TZ)"
  exit $rc
fi
flock "$LOCK" bash "$0" "$RUN" "$CK" "$TAG" --gpu-stage || { echo "GPU stage failed"; exit 1; }
timeout 3600 $SIMPY -u "$D/e5_offline_fk.py" "$DUMP" --out-prefix "$D/offline/$TAG"
echo "GATE_DONE rc=$? $(date -u +%FT%TZ)"
