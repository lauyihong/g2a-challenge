#!/bin/bash
# Placement-precision batch 2 (2026-10-20): common launcher for the four GPU0-3 runs (train_b2.py). Writes only under
# evaluation/precision_20261019/batch2/ (logs/, runs/, tmp/, jax-cache/, scratch/, results/).
#
#   run_b2.sh train VARIANT GPU     FOREGROUND (meant as the body of a systemd unit, see queue_b2.sh): the run
#                                   batch2/runs/<registered name>. VARIANT: auxe6 | e1twin | auxr07 | e6s43.
#                                   Refuses (no file written except the refusal on stderr) unless
#                                     * GPU is 0, 1, 2 or 3 (GPU4 MolmoAct2 / MT v2 control, GPU5 F1, GPU6/7 production),
#                                     * the run directory does not exist,
#                                     * batch2/tmp/gpu<GPU>.lock can be taken without waiting (held for the whole run),
#                                     * the GPU has no compute process and < 1024 MiB in use (checked under the lock).
#                                   Then: E1's environment (triton gemm off, no preallocation override = trainer default
#                                   memory fraction .90, offline), trainer deadline = now + timeout - 30 min (graceful
#                                   stop, final checkpoint saved), timeout 8 h (AUX variants) / 6 h (E1/E6 variants).
#                                   Log: batch2/logs/<name>.log.
#   run_b2.sh gpucheck GPU          only the GPU rule and the idle check (exit 0 idle, 2 not allowed, 3 busy)
#   run_b2.sh cpu-check [main|tiny] CPU checks (check_b2.py; JAX_PLATFORMS=cpu, no GPU, nice 10, CPUs 144-191)
#                                   -> batch2/results/check_b2_<group>.json
#   run_b2.sh name VARIANT          print the registered run name
# Test hooks (only together with B2_DRY_RUN=1): B2_NVIDIA_SMI=<fake nvidia-smi>. With B2_DRY_RUN=1 'train' prints the
# command it would run and exits 0 after all checks (no lock file is created in dry runs).
set -u
B=/nvme4/tower-challenge-training
P=$B/evaluation/precision_20261019
D=$P/batch2
PY=$B/comparison/vendor/openpi/.venv/bin/python
DRY=${B2_DRY_RUN:-0}
NVSMI=nvidia-smi
if [ -n "${B2_NVIDIA_SMI:-}" ]; then
  [ "$DRY" = 1 ] || { echo "run_b2.sh: B2_NVIDIA_SMI is a test hook and needs B2_DRY_RUN=1; refusing" >&2; exit 2; }
  NVSMI=$B2_NVIDIA_SMI
fi

gpu_allowed() {
  case "$1" in 0|1|2|3) return 0 ;; esac
  echo "run_b2.sh: GPU '$1' refused: batch-2 runs use GPU0-3 only (GPU4 MolmoAct2/MT v2 control, GPU5 F1, GPU6/7 production)" >&2
  return 2
}

gpu_idle() {   # $1 = GPU index (already allowed)
  local uuid used
  uuid=$("$NVSMI" --query-gpu=uuid --format=csv,noheader -i "$1" | tr -d ' ') || { echo "run_b2.sh: nvidia-smi failed" >&2; return 3; }
  [ -n "$uuid" ] || { echo "run_b2.sh: no uuid for GPU$1" >&2; return 3; }
  if "$NVSMI" --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | grep -qx "$uuid"; then
    echo "run_b2.sh: GPU$1 already has a compute process; refusing" >&2; return 3
  fi
  used=$("$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' ')
  case "$used" in ''|*[!0-9]*) echo "run_b2.sh: cannot read GPU$1 memory ('$used')" >&2; return 3 ;; esac
  if [ "$used" -ge 1024 ]; then echo "run_b2.sh: GPU$1 has ${used} MiB in use; refusing" >&2; return 3; fi
  return 0
}

variant_timeout() {
  case "$1" in
    auxe6|auxr07) echo 28800 ;;
    e1twin|e6s43) echo 21600 ;;
    *) echo "run_b2.sh: unknown variant '$1' (auxe6 | e1twin | auxr07 | e6s43)" >&2; return 2 ;;
  esac
}

MODE=${1:-}
case "$MODE" in
  train)
    [ $# -eq 3 ] || { echo "usage: run_b2.sh train VARIANT GPU" >&2; exit 2; }
    VARIANT=$2; GPU=$3
    TMO=$(variant_timeout "$VARIANT") || exit 2
    gpu_allowed "$GPU" || exit 2
    NAME=$(cd "$B" && "$PY" "$D/train_b2.py" --variant "$VARIANT" --print-name) || { echo "run_b2.sh: cannot get the run name" >&2; exit 2; }
    case "$NAME" in ''|*[!A-Za-z0-9_.-]*) echo "run_b2.sh: bad run name '$NAME'" >&2; exit 2 ;; esac
    [ ! -e "$D/runs/$NAME" ] || { echo "run_b2.sh: run $D/runs/$NAME exists; refusing" >&2; exit 2; }
    if [ "$DRY" = 1 ]; then
      gpu_idle "$GPU" || exit 3
    else
      mkdir -p "$D/logs" "$D/tmp" "$D/runs" "$D/jax-cache"
      exec 9>>"$D/tmp/gpu$GPU.lock"
      flock -n 9 || { echo "run_b2.sh: $D/tmp/gpu$GPU.lock is held (another batch-2 run on GPU$GPU); refusing" >&2; exit 4; }
      gpu_idle "$GPU" || exit 3
    fi
    DL=$(date -u -d "+$((TMO - 1800)) seconds" +%Y-%m-%dT%H:%M:%S+00:00)
    LOG=$D/logs/$NAME.log
    export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
    export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
    unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS AUX_TINY_TEST
    CMD="timeout $TMO $PY -u $D/train_b2.py --variant $VARIANT --name $NAME --deadline-utc $DL"
    if [ "$DRY" = 1 ]; then
      echo "B2_DRY_RUN train variant=$VARIANT gpu=$GPU name=$NAME log=$LOG"
      echo "B2_DRY_RUN would run (cwd $B, CUDA_VISIBLE_DEVICES=$GPU): $CMD"
      exit 0
    fi
    cd "$B" || exit 1
    echo "$(date -u +%FT%TZ) B2_LAUNCH variant=$VARIANT gpu=$GPU name=$NAME timeout=$TMO deadline=$DL lock=$D/tmp/gpu$GPU.lock" >> "$LOG"
    # the lock (fd 9) stays held by timeout/python for the whole run
    exec timeout "$TMO" "$PY" -u "$D/train_b2.py" --variant "$VARIANT" --name "$NAME" --deadline-utc "$DL" >> "$LOG" 2>&1
    ;;
  gpucheck)
    [ $# -eq 2 ] || { echo "usage: run_b2.sh gpucheck GPU" >&2; exit 2; }
    gpu_allowed "$2" || exit 2
    gpu_idle "$2" || exit 3
    echo "GPU$2 idle"
    ;;
  name)
    [ $# -eq 2 ] || { echo "usage: run_b2.sh name VARIANT" >&2; exit 2; }
    variant_timeout "$2" > /dev/null || exit 2
    cd "$B" && exec "$PY" "$D/train_b2.py" --variant "$2" --print-name
    ;;
  cpu-check)
    GROUP=${2:-main}
    case "$GROUP" in main|tiny) ;; *) echo "usage: run_b2.sh cpu-check [main|tiny]" >&2; exit 2 ;; esac
    mkdir -p "$D/logs" "$D/results" "$D/tmp" "$D/scratch"
    TS=$(date -u +%Y%m%dT%H%M%SZ)
    LOG=$D/logs/check_b2_${GROUP}_$TS.log
    echo "log $LOG" >&2
    cd "$B" || exit 1
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
      OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp \
      timeout 5400 nice -n 10 taskset -c 144-191 "$PY" -u "$D/check_b2.py" "$GROUP" > "$LOG" 2>&1
    RC=$?
    tail -3 "$LOG"
    echo "check_b2 $GROUP exit $RC"
    exit $RC
    ;;
  *)
    sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 2 ;;
esac
