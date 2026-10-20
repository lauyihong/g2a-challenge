#!/bin/bash
# serve_v6 smoke + equivalence, rev2 (2026-10-19, GPU policy of 18:15 UTC). rev1 ran on GPU5 under gpu5.lock at
# 17:19-17:22 UTC (history/rev1_gpu5_20261019/smoke_serve_v6.sh, evidence in smoke/ and logs/smoke.out); rev2 only
# changes the GPU, the lock and the output folder, so re-runs never overwrite the rev1 evidence.
# Run detached:  E5_GPU=7 setsid nohup bash smoke_serve_v6.sh > logs/smoke_<tag>.out 2>&1 < /dev/null &
#   E5_GPU (default 7), E5_MEM (default 0.22), PORT (default 9291), E5_SMOKE_TAG (default UTC stamp)
#   E5_SMOKE_MODES (default "sample10 zero1 mean8"), E5_DRY_RUN=1 (checks only, nothing started).
# Holds the exclusive GPU lock of e5_gpu_policy.sh for the whole run (waits at most 20 min for it).
# For each MODE, one after another on 127.0.0.1:PORT:
#   run_serve_eval6.sh (E1 final, hold 100) -> wait READY -> local_protocol_check.py (pi05_v2_20261013)
#   -> episode_check.py (deployment/task32_v4_20261016) -> e5_ws_record.py -> stop that server (only our own PID).
# Then e5_equivalence.py in-process, comparing the recordings with serve_v4 / serve_v6 candidates.
# Not run: deployment/task32_v4_20261016/test_camfix_equivalence.py (it opens all 55 HDF5s incl. the test split, and
# needs a serve_v3 endpoint); e5_equivalence.py covers the serve_v4 comparison with validation inputs only.
set -u -o pipefail
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
PY=$B/comparison/vendor/openpi/.venv/bin/python
RUN=pi05v3_G_events_s42_cont7500_lr5e6_20261015
GPU=${E5_GPU:-7}
MEM=${E5_MEM:-0.22}
PORT=${PORT:-9291}
TAG=${E5_SMOKE_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
MODES=${E5_SMOKE_MODES:-sample10 zero1 mean8}
O=$D/smoke/rev2_$TAG
case "$TAG" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad tag $TAG"; exit 2;; esac
. "$D/e5_gpu_policy.sh"
if [ "${1:-}" != --locked ]; then
  e5_gpu_check "$GPU" "$MEM" || exit $?
  [ -e "$O" ] && { echo "REFUSED $O exists"; exit 3; }
  if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening"; exit 3; fi
  if [ "${E5_DRY_RUN:-0}" = 1 ]; then
    e5_lock_probe "$E5_GPU_LOCK" || exit 3
    echo "DRY_RUN_OK smoke GPU=$GPU MEM=$MEM lock=$E5_GPU_LOCK out=$O modes=$MODES"; exit 0
  fi
  mkdir -p "$O" "$D/logs"
  export E5_SMOKE_TAG=$TAG
  if [ "$E5_GPU_LOCK" = none ]; then exec timeout 5400 bash "$0" --locked; fi
  exec flock -w 1200 -E 75 "$E5_GPU_LOCK" timeout 5400 bash "$0" --locked
fi
echo "LOCK_ACQUIRED $(date -u +%FT%TZ) GPU=$GPU MEM=$MEM tag=$TAG"
e5_gpu_check "$GPU" "$MEM" || exit $?
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TMPDIR=$D/tmp
mkdir -p "$D/tmp"
cd "$B" || exit 1
ok=1
WS=""
for MODE in $MODES; do
  KEY=e5smoke-$TAG-$MODE
  echo "START $MODE $(date -u +%FT%TZ)"
  E5_LOCK=none timeout 1800 sh "$D/run_serve_eval6.sh" "$GPU" "$KEY" "$RUN" final "eval-e5smoke-E1-$MODE-hold100" "$PORT" 100 "$MEM" "$MODE" &
  SPID=$!
  ready=0
  for i in $(seq 1 180); do
    if tail -n 3 "$D/serve/$KEY.log" 2>/dev/null | grep -q "READY_LOCALHOST $PORT"; then ready=1; break; fi
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  echo "READY=$ready $MODE $(date -u +%FT%TZ)"; tail -n 2 "$D/serve/$KEY.log"
  if [ $ready = 1 ]; then
    timeout 600 $PY $B/evaluation/pi05_v2_20261013/local_protocol_check.py --port $PORT --output "$O/protocol_check_$MODE.json" | tail -c 600 || ok=0
    timeout 900 $PY $B/deployment/task32_v4_20261016/episode_check.py --port $PORT --run $RUN --obslog "$D/serve/obslog/$KEY.jsonl" \
      --output "$O/episode_check_$MODE.json" | tail -c 300 || ok=0
    timeout 600 $PY "$D/e5_ws_record.py" --port $PORT --output "$O/ws_$MODE.npz" || ok=0
    WS="$WS $MODE=$O/ws_$MODE.npz"
    nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.free --format=csv,noheader
  else
    ok=0
  fi
  kill -TERM $SPID 2>/dev/null
  for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
  for i in $(seq 1 15); do ss -ltn | grep -q "[:.]$PORT " || break; sleep 2; done
  echo "STOPPED $MODE $(date -u +%FT%TZ) port_open=$(ss -ltn | grep -c "[:.]$PORT ")"
done
echo "EQUIVALENCE $(date -u +%FT%TZ)"
e5_gpu_check "$GPU" "$MEM" || exit $?
CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  timeout 3000 $PY "$D/e5_equivalence.py" --output "$O/equivalence.json" --ws $WS || ok=0
echo "SMOKE_DONE ok=$ok $(date -u +%FT%TZ)"
