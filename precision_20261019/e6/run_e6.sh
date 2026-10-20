#!/bin/sh
# E6 launcher (2026-10-19): E1 recipe on comparison/prepared_relabel_v6 via train_e6.py (comparison_pi05_v3.py unmodified).
# Same environment as E1/E4 (evaluation/pi05_v5_20261017/run_v5.sh): training root, openpi venv, triton gemm off.
#
#   run_e6.sh check                          CPU parity check (check_e6.py), no GPU; writes e6/e6_check.json
#   run_e6.sh preflight 4 DEADLINE_UTC       foreground: 3-step scratch runs 'e1ref' (E1's data; must reproduce E1's
#                                            first-step loss) and 'e6' under e6/scratch/preflight_<utc>, then
#                                            preflight_e6.py (writes e6/preflight_<tag>.json, removes scratch checkpoints)
#   run_e6.sh train GPU NAME DEADLINE_UTC    background (nohup, timeout 5 h): the E6 run comparison/runs/NAME
#
# GPU policy (user-approved 2026-10-19 18:15 UTC):
#   preflight (a GPU smoke): GPU4 only, only when precision_20261019/GPU4_OPEN exists, holding
#     flock precision_20261019/gpu4.lock for the whole preflight (wait <= 20 min), with
#     XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 (E1-recipe peak is ~57 GB, E4 logs).
#   train (the real run, launched by the main session): GPU0-3 only.
#   GPU5 (official MT endpoint) and GPU6/7 (production endpoints) are never accepted.
# The chosen GPU must have no compute process and < 1024 MiB in use (checked after the lock is held).
# 'train' also requires e6/precheck_result.json (the AutoDL paired replay precheck, copied back) to say
# "passed": true, unless E6_SKIP_PRECHECK=1 is set explicitly. Logs: e6/logs/.
set -u
B=/nvme4/tower-challenge-training
P=$B/evaluation/precision_20261019
E6=$P/e6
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
  export TMPDIR=$E6/tmp
  mkdir -p "$E6/logs" "$TMPDIR"
}

MODE=${1:-}
case "$MODE" in
  check)
    mkdir -p "$E6/logs" "$E6/scratch"
    cd "$B" || exit 1
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TMPDIR=$E6/scratch \
      timeout 3600 nice -n 10 "$PY" -u "$E6/check_e6.py" >> "$E6/logs/check_e6.log" 2>&1
    echo "check exit $?"
    ;;
  preflight)
    [ $# -eq 3 ] || { echo "usage: run_e6.sh preflight 4 DEADLINE_UTC" >&2; exit 2; }
    GPU=$2; DL=$3
    [ "$GPU" = 4 ] || { echo "E6 GPU smoke/preflight runs on GPU4 only (got '$GPU')" >&2; exit 2; }
    [ -e "$P/GPU4_OPEN" ] || { echo "GPU4 is not open yet ($P/GPU4_OPEN missing)" >&2; exit 7; }
    exec 9>>"$P/gpu4.lock"
    flock -w 1200 9 || { echo "gpu4.lock not acquired within 20 min" >&2; exit 8; }
    gpu_free "$GPU" || exit $?
    gpu_env "$GPU"
    export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
    TAG=preflight_$(date -u +%Y%m%dT%H%M%SZ); ROOT=$E6/scratch/$TAG; LOG=$E6/logs/$TAG.log
    echo "PREFLIGHT_START $(date -u +%FT%TZ) gpu=$GPU root=$ROOT" >> "$LOG"
    cd "$B" || exit 1
    timeout 3600 "$PY" -u "$E6/train_e6.py" --name e1ref --deadline-utc "$DL" --runs-root "$ROOT" --smoke-steps 3 --data e1ref >> "$LOG" 2>&1 || { echo "e1ref preflight failed, see $LOG" >&2; exit 4; }
    gpu_free "$GPU" || exit $?
    timeout 3600 "$PY" -u "$E6/train_e6.py" --name e6 --deadline-utc "$DL" --runs-root "$ROOT" --smoke-steps 3 >> "$LOG" 2>&1 || { echo "e6 preflight failed, see $LOG" >&2; exit 5; }
    "$PY" -u "$E6/preflight_e6.py" "$ROOT" >> "$LOG" 2>&1
    RC=$?; echo "PREFLIGHT_END $(date -u +%FT%TZ) rc=$RC" >> "$LOG"; tail -2 "$LOG"; exit $RC
    ;;
  train)
    [ $# -eq 4 ] || { echo "usage: run_e6.sh train GPU NAME DEADLINE_UTC" >&2; exit 2; }
    GPU=$2; NAME=$3; DL=$4
    case "$GPU" in 0|1|2|3) ;; *) echo "E6 training uses GPU0-3 only (got '$GPU')" >&2; exit 2 ;; esac
    gpu_free "$GPU" || exit $?
    if [ "${E6_SKIP_PRECHECK:-0}" != 1 ]; then
      "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$E6/precheck_result.json'))['criteria']['passed'] else 1)" \
        || { echo "paired replay precheck has not passed (e6/precheck_result.json)" >&2; exit 6; }
    fi
    [ ! -e "$B/comparison/runs/$NAME" ] || { echo "run $NAME exists" >&2; exit 2; }
    gpu_env "$GPU"
    cd "$B" || exit 1
    nohup timeout 18000 "$PY" -u "$E6/train_e6.py" --name "$NAME" --deadline-utc "$DL" >> "$E6/logs/$NAME.log" 2>&1 &
    echo "started E6 $NAME on GPU$GPU pid $! log $E6/logs/$NAME.log"
    ;;
  *)
    echo "usage: run_e6.sh check | preflight 4 DEADLINE_UTC | train GPU NAME DEADLINE_UTC" >&2; exit 2 ;;
esac
