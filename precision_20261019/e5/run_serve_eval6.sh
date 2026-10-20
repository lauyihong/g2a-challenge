#!/bin/sh
# Evaluation-only serve_v6 launcher (E5 inference modes), rev2 (2026-10-19, GPU policy of 18:15 UTC). Localhost only
# (serve_v6 binds 127.0.0.1); never routed through the public gateway. Same environment as run_serve_eval4.sh plus the
# GPU guards of e5_gpu_policy.sh. rev1 (GPU5, shared gpu5.lock) is kept in history/rev1_gpu5_20261019/.
# usage: run_serve_eval6.sh GPU KEY RUN CHECKPOINT POLICY_ID PORT DONE_HOLD_STEPS MEM_FRACTION INFERENCE_MODE
#   INFERENCE_MODE: sample10 | zero1 | steps1 | mean8
#   e.g. sh run_serve_eval6.sh 7 v007-e1-zero1 pi05v3_G_events_s42_cont7500_lr5e6_20261015 final \
#          eval-pi05-E1-final-hold100-camfix-zero1 9281 100 .22 zero1
# Guards (refuse to start, exit 3; bad arguments exit 2), see e5_gpu_policy.sh:
#   GPU5, GPU6, GPU2 always; GPU7 only with MEM_FRACTION <= 0.22 and >= 30 GiB free; GPU4 only with E5_ALLOW_GPU=4,
#   GPU4_OPEN and an idle GPU; GPU0/1/3 only with E5_ALLOW_GPU=<gpu> and an idle GPU; any GPU: free memory below
#   MEM_FRACTION x total + 1 GiB; PORT already listening.
# Lock: on GPU7/GPU4 the server holds an EXCLUSIVE non-blocking flock on precision_20261019/gpu<N>.lock for its whole
#   life (one E5 GPU job per card at a time); it refuses at once if the lock is held. The lock fd is inherited by the
#   server, whose PID is this script's PID (exec): kill -TERM that PID to stop it and release the lock.
#   E5_LOCK=none skips the lock only when the caller already holds it (smoke_serve_v6.sh does).
# E5_DRY_RUN=1: run every check (and probe the lock), print the command, start nothing.
# E5_DRY_RUN=exec (tests only, needs E5_TEST_LOCK_DIR): take the test lock as for a real start, then exec 'sleep'.
# Logs: e5/serve/KEY.log; manifest e5/serve/KEY_manifest.json; obslog e5/serve/obslog/KEY.jsonl.
set -u
[ $# -eq 9 ] || { echo "usage: $0 GPU KEY RUN CK PID PORT HOLD MEM MODE" >&2; exit 2; }
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; HOLD=$7; MEM=$8; MODE=$9
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
case "$MODE" in sample10|zero1|steps1|mean8) ;; *) echo "REFUSED bad mode $MODE" >&2; exit 2;; esac
case "$CK" in best|final) ;; *) echo "REFUSED bad checkpoint $CK" >&2; exit 2;; esac
case "$PORT" in ''|*[!0-9]*) echo "REFUSED bad port $PORT" >&2; exit 2;; esac
case "$HOLD" in ''|*[!0-9]*) echo "REFUSED bad done-hold $HOLD" >&2; exit 2;; esac
case "$KEY" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad key $KEY" >&2; exit 2;; esac
. "$D/e5_gpu_policy.sh"
e5_gpu_check "$GPU" "$MEM" || exit $?
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening" >&2; exit 3; fi
LOCK=$E5_GPU_LOCK
[ "${E5_LOCK:-}" = none ] && LOCK=none
e5_lock_probe "$LOCK" || exit 3
PY=$B/comparison/vendor/openpi/.venv/bin/python
if [ "${E5_DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN_OK GPU=$GPU MEM=$MEM lock=$LOCK cmd: $PY -u $D/serve_v6.py --key $KEY --run $RUN --checkpoint $CK --policy-id $PID --port $PORT --done-hold $HOLD --inference-mode $MODE"
  exit 0
fi
cd "$B" || exit 1
umask 077
mkdir -p "$D/serve" "$D/tmp"
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
if [ "${E5_DRY_RUN:-0}" = exec ]; then
  # Test of the lock hand-over only: requires the test lock dir, takes the test lock exactly as below and execs
  # 'sleep E5_TEST_SLEEP' in place of the server (no python, no GPU, nothing written to serve/).
  [ -n "${E5_TEST_LOCK_DIR:-}" ] || { echo "REFUSED exec test needs E5_TEST_LOCK_DIR" >&2; exit 2; }
  if [ "$LOCK" != none ]; then
    exec 9<"$LOCK" || { echo "REFUSED cannot open $LOCK" >&2; exit 3; }
    flock -n 9 || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
  fi
  echo "EXEC_TEST pid=$$ lock=$LOCK"
  exec sleep "${E5_TEST_SLEEP:-4}"
fi
if [ "$LOCK" != none ]; then
  # The lock is taken on fd 9 by this shell and inherited by the python process it execs, so the server process
  # itself holds the lock: this script's PID becomes the server's PID, and stopping that PID releases the lock.
  exec 9<"$LOCK" || { echo "REFUSED cannot open $LOCK" >&2; exit 3; }
  flock -n 9 || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
fi
echo "LAUNCH $(date -u +%FT%TZ) pid=$$ GPU=$GPU MEM=$MEM lock=$LOCK mode=$MODE port=$PORT" >> "$D/serve/$KEY.log"
exec $PY -u $D/serve_v6.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" --port "$PORT" \
  --done-hold "$HOLD" --inference-mode "$MODE" >> "$D/serve/$KEY.log" 2>&1
