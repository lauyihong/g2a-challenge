#!/bin/bash
# E5 offline gate, rev2 (2026-10-19, GPU policy of 18:15 UTC). rev1 (GPU5, gpu5.lock) produced the E1-final results
# in offline/ at 17:25-17:56 UTC and is kept in history/rev1_gpu5_20261019/run_offline_gate.sh; rev2 only changes the
# GPU, the lock and adds the overwrite guard.
# Run detached:  setsid nohup bash run_offline_gate.sh [RUN] [CHECKPOINT] [TAG] > logs/gate_<TAG>.out 2>&1 < /dev/null &
#   E5_GPU (default 7), E5_MEM (default 0.22), E5_DUMP_ARGS (extra e5_offline_dump.py args, e.g. "--mean-batch 8"
#   if batch 16 does not fit in 0.22 of GPU7; that changes the m128 keys), E5_DUMP_SUFFIX, E5_DRY_RUN=1.
# Stage 1 (GPU, exclusive lock of e5_gpu_policy.sh, waits <= 20 min for it, <= 2 h timeout):
#   e5_offline_dump.py -> offline/e5_dump_<RUN>__<CK><SUFFIX>.npz (+ .sha256.json). Refuses to overwrite a dump.
# Stage 2 (CPU, simulation venv, after the lock is released): e5_offline_fk.py -> offline/<TAG>_results.json / _summary.md
set -u -o pipefail
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
PY=$B/comparison/vendor/openpi/.venv/bin/python
SIMPY=$B/evaluation/simulation/.venv/bin/python
RUN=${1:-pi05v3_G_events_s42_cont7500_lr5e6_20261015}
CK=${2:-final}
TAG=${3:-e5_gate_${RUN}__${CK}}
GPU=${E5_GPU:-7}
MEM=${E5_MEM:-0.22}
EXTRA=${E5_DUMP_ARGS:-}
DUMP=$D/offline/e5_dump_${RUN}__${CK}${E5_DUMP_SUFFIX:-}.npz
case "$CK" in best|final) ;; *) echo "REFUSED bad checkpoint $CK"; exit 2;; esac
case "$RUN$TAG${E5_DUMP_SUFFIX:-}" in *[!A-Za-z0-9._-]*) echo "REFUSED bad run/tag/suffix"; exit 2;; esac
. "$D/e5_gpu_policy.sh"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TMPDIR=$D/tmp
if [ "${4:-}" = --gpu-stage ]; then
  echo "LOCK_ACQUIRED $(date -u +%FT%TZ) GPU=$GPU MEM=$MEM"
  e5_gpu_check "$GPU" "$MEM" || exit $?
  [ -e "$DUMP" ] && { echo "REFUSED $DUMP exists"; exit 3; }
  cd "$B" || exit 1
  export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  T0=$(date +%s)
  timeout 7200 $PY -u "$D/e5_offline_dump.py" --run "$RUN" --checkpoint "$CK" --out "$DUMP" $EXTRA
  rc=$?
  echo "GPU_STAGE_DONE rc=$rc gpu_seconds=$(( $(date +%s) - T0 )) $(date -u +%FT%TZ)"
  exit $rc
fi
e5_gpu_check "$GPU" "$MEM" || exit $?
[ -e "$DUMP" ] && { echo "REFUSED $DUMP exists (rev1 evidence is never overwritten; set E5_DUMP_SUFFIX)"; exit 3; }
[ -e "$D/offline/${TAG}_results.json" ] && { echo "REFUSED offline/${TAG}_results.json exists (pass another TAG)"; exit 3; }
[ -d "$B/comparison/runs/$RUN" ] || { echo "REFUSED no run directory $RUN"; exit 2; }
if [ "${E5_DRY_RUN:-0}" = 1 ]; then
  e5_lock_probe "$E5_GPU_LOCK" || exit 3
  echo "DRY_RUN_OK gate GPU=$GPU MEM=$MEM lock=$E5_GPU_LOCK dump=$DUMP tag=$TAG extra='$EXTRA'"; exit 0
fi
mkdir -p "$D/offline" "$D/logs" "$D/tmp"
if [ "$E5_GPU_LOCK" = none ]; then
  bash "$0" "$RUN" "$CK" "$TAG" --gpu-stage || { echo "GPU stage failed"; exit 1; }
else
  flock -w 1200 -E 75 "$E5_GPU_LOCK" bash "$0" "$RUN" "$CK" "$TAG" --gpu-stage || { echo "GPU stage failed or lock not obtained in 20 min"; exit 1; }
fi
cd "$B" || exit 1
timeout 3600 $SIMPY -u "$D/e5_offline_fk.py" "$DUMP" --out-prefix "$D/offline/$TAG"
echo "GATE_DONE rc=$? $(date -u +%FT%TZ)"
