#!/bin/sh
# usage: run_smoke.sh [MODE ...]                 (E4-PC smokes, 2026-10-19; default: rw1 re4 rpc3)
# GPU policy of 2026-10-19 18:15 UTC: GPU5 is an official endpoint and is NEVER used. Smokes run on GPU4 only, only
# after the main session has created evaluation/precision_20261019/GPU4_OPEN, under the shared gpu4.lock (one
# acquisition for all modes, waits up to 2 h), 30 min timeout per mode, no preallocation.
# 2-step smokes of train_e4pc.py with E1/E4's exact settings (init G42@15000, seed 42, batch 8, lr 5e-6, events):
#   real optimizer path (memory fraction 0.9, needs >= 60 GiB free on GPU4; ~53 GB peak):
#   rw1   --place-loss-weight 1 --smoke-real                     steps 1-2 train_loss + grad_norm bitwise vs E1
#   re4   --place-loss-weight 3 --e4-original-mask --smoke-real  steps 1-2 weighted/unweighted loss, batch weight,
#                                                                grad_norm bitwise vs E4 (harness check)
#   rpc3  --place-loss-weight 3 --smoke-real                     the E4-PC mask: step-1 unweighted loss bitwise vs E1,
#                                                                c / shares / window count vs the CPU test
#   forward-only stand-ins (memory fraction 0.25, >= 25 GiB free; what ran on GPU5 before the policy change):
#   w1 e4 pc3 w1nc e4nc  (see train_e4pc.py)
# Run directories go to smoke/runs/ (no evaluation, no checkpoints: main() is stopped before step 3); reports to
# smoke/smoke_<MODE>.json (+ .sha256); log logs/smoke_<UTC>.log.
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
P=/nvme4/tower-challenge-training/evaluation/precision_20261019
LOCK=$P/gpu4.lock
PY=/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python
G42=/nvme4/tower-challenge-training/comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params
[ $# -gt 0 ] || set -- rw1 re4 rpc3
for MODE in "$@"; do
  case $MODE in rw1|re4|rpc3|w1|e4|pc3|w1nc|e4nc) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
done
[ -f "$P/GPU4_OPEN" ] || { echo "run_smoke.sh: $P/GPU4_OPEN missing (GPU4 not opened by the main session)" >&2; exit 3; }
cd /nvme4/tower-challenge-training || exit 1
mkdir -p "$D/logs" "$D/tmp" "$D/smoke"
export CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR="$D/tmp"
TAG=$(date -u +%Y%m%dT%H%M%SZ)
DEADLINE=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%M:%S+00:00)
COMMON="--seed 42 --steps 7500 --batch-size 8 --peak-lr 5e-6 --warmup-steps 100 --phase-input events --eval-every 500 --init-params $G42 --deadline-utc $DEADLINE --smoke-steps 2 --smoke-root $D/smoke"
LOG="$D/logs/smoke_$TAG.log"
echo "$(date -u +%FT%TZ) waiting for gpu4.lock (modes: $*)" >> "$LOG"
flock -w 7200 "$LOCK" sh -c '
  PY=$1; D=$2; TAG=$3; COMMON=$4; P=$5; shift 5
  rc=0
  for MODE in "$@"; do
    case $MODE in
      rw1)  EXTRA="--place-loss-weight 1 --smoke-real"; FRAC=0.9; NEED=61440 ;;
      re4)  EXTRA="--place-loss-weight 3 --e4-original-mask --smoke-real"; FRAC=0.9; NEED=61440 ;;
      rpc3) EXTRA="--place-loss-weight 3 --smoke-real"; FRAC=0.9; NEED=61440 ;;
      w1)   EXTRA="--place-loss-weight 1"; FRAC=0.25; NEED=25600 ;;
      e4)   EXTRA="--place-loss-weight 3 --e4-original-mask"; FRAC=0.25; NEED=25600 ;;
      pc3)  EXTRA="--place-loss-weight 3"; FRAC=0.25; NEED=25600 ;;
      w1nc) EXTRA="--place-loss-weight 1 --smoke-no-callback"; FRAC=0.25; NEED=25600 ;;
      e4nc) EXTRA="--place-loss-weight 3 --e4-original-mask --smoke-no-callback"; FRAC=0.25; NEED=25600 ;;
    esac
    [ -f "$P/GPU4_OPEN" ] || { echo "GPU4_OPEN disappeared" >&2; exit 3; }
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 4) || exit 4
    if [ "$free" -lt "$NEED" ]; then echo "$(date -u +%FT%TZ) GPU4 has only ${free} MiB free (< $NEED), $MODE not run" >&2; rc=3; continue; fi
    echo "$(date -u +%FT%TZ) smoke $MODE start (GPU4 free ${free} MiB, mem fraction $FRAC)"
    XLA_PYTHON_CLIENT_MEM_FRACTION=$FRAC timeout 1800 "$PY" -u "$D/train_e4pc.py" --name "smoke_${MODE}_$TAG" $COMMON $EXTRA \
      --smoke-report "$D/smoke/smoke_${MODE}.json"
    r=$?
    [ $r -eq 0 ] || rc=$r
    echo "$(date -u +%FT%TZ) smoke $MODE exit $r"
  done
  exit $rc
' sh "$PY" "$D" "$TAG" "$COMMON" "$P" "$@" >> "$LOG" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) all done exit $rc" >> "$LOG"
exit $rc
