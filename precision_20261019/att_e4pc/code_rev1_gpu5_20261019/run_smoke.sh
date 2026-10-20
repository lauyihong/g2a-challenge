#!/bin/sh
# usage: run_smoke.sh [MODE ...]                       (E4-PC GPU5 smoke, 2026-10-19; default: w1 e4 pc3 w1nc e4nc)
# 2-step forward-only smokes of train_e4pc.py with E1/E4's exact settings, one GPU5 lock acquisition (waits up to
# 2 h), >= 25 GiB free on GPU5 checked after taking it, 30 min timeout each, GPU5 only, no preallocation, 0.25:
#   w1    --place-loss-weight 1                     step-1 loss vs E1's recorded step-1 train_loss
#   e4    --place-loss-weight 3 --e4-original-mask  harness check: step 1 vs E4's recorded weighted/unweighted loss,
#                                                   batch weight and c (E4's own place/release mask)
#   pc3   --place-loss-weight 3                     the E4-PC mask: c, step/weight share, batch weights, weighted loss
#                                                   recomputed on host from the captured chunked loss
#   w1nc / e4nc   as w1 / e4 without the host callback (closest forward-only program; bitwise attempt)
# Every report also checks the normaliser arrays (vs E1, E4) and the run settings (vs E1).
# Run directories and reports go to smoke/ (no checkpoints: the stand-in stops main() before step 3).
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
LOCK=/nvme4/tower-challenge-training/evaluation/precision_20261019/gpu5.lock
PY=/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python
G42=/nvme4/tower-challenge-training/comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params
[ $# -gt 0 ] || set -- w1 e4 pc3 w1nc e4nc
for MODE in "$@"; do
  case $MODE in w1|e4|pc3|w1nc|e4nc) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
done
cd /nvme4/tower-challenge-training || exit 1
mkdir -p "$D/logs" "$D/tmp" "$D/smoke"
export CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR="$D/tmp"
TAG=$(date -u +%Y%m%dT%H%M%SZ)
DEADLINE=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%M:%S+00:00)
COMMON="--seed 42 --steps 7500 --batch-size 8 --peak-lr 5e-6 --warmup-steps 100 --phase-input events --eval-every 500 --init-params $G42 --deadline-utc $DEADLINE --smoke-steps 2 --smoke-root $D/smoke"
LOG="$D/logs/smoke_$TAG.log"
echo "$(date -u +%FT%TZ) waiting for GPU5 lock (modes: $*)" >> "$LOG"
flock -w 7200 "$LOCK" sh -c '
  PY=$1; D=$2; TAG=$3; COMMON=$4; shift 4
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5) || exit 4
  if [ "$free" -lt 25600 ]; then echo "GPU5 has only ${free} MiB free" >&2; exit 3; fi
  echo "$(date -u +%FT%TZ) lock taken, GPU5 free ${free} MiB"
  rc=0
  for MODE in "$@"; do
    case $MODE in
      w1)   EXTRA="--place-loss-weight 1" ;;
      e4)   EXTRA="--place-loss-weight 3 --e4-original-mask" ;;
      pc3)  EXTRA="--place-loss-weight 3" ;;
      w1nc) EXTRA="--place-loss-weight 1 --smoke-no-callback" ;;
      e4nc) EXTRA="--place-loss-weight 3 --e4-original-mask --smoke-no-callback" ;;
    esac
    echo "$(date -u +%FT%TZ) smoke $MODE start"
    timeout 1800 "$PY" -u "$D/train_e4pc.py" --name "smoke_${MODE}_$TAG" $COMMON $EXTRA --smoke-report "$D/smoke/smoke_${MODE}.json" || rc=$?
    echo "$(date -u +%FT%TZ) smoke $MODE exit $rc"
  done
  exit $rc
' sh "$PY" "$D" "$TAG" "$COMMON" "$@" >> "$LOG" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) all done exit $rc" >> "$LOG"
exit $rc
