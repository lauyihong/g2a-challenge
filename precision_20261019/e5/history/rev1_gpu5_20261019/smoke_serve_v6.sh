#!/bin/bash
# serve_v6 smoke + equivalence on GPU5 (2026-10-19). Run detached:  nohup bash smoke_serve_v6.sh > logs/smoke.out 2>&1 &
# Holds the exclusive GPU5 lock for the whole run (one GPU5 job at a time across precision components).
# For MODE in sample10 zero1 mean8, one after another on 127.0.0.1:PORT:
#   start run_serve_eval6.sh (E1 final, hold 100, mem .25) -> wait READY -> local_protocol_check.py (pi05_v2_20261013)
#   -> episode_check.py (deployment/task32_v4_20261016) -> e5_ws_record.py -> stop that server (only our own PID).
# Then e5_equivalence.py in-process, comparing the recordings with serve_v4 / serve_v6 candidates.
# Not run: deployment/task32_v4_20261016/test_camfix_equivalence.py (it opens all 55 HDF5s incl. the test split, and
# needs a serve_v3 endpoint); e5_equivalence.py covers the serve_v4 comparison with validation inputs only.
set -u -o pipefail
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
LOCK=$B/evaluation/precision_20261019/gpu5.lock
PY=$B/comparison/vendor/openpi/.venv/bin/python
RUN=pi05v3_G_events_s42_cont7500_lr5e6_20261015
PORT=${PORT:-9291}
O=$D/smoke
if [ "${1:-}" != --locked ]; then
  mkdir -p "$O" "$D/logs"
  exec flock "$LOCK" timeout 5400 bash "$0" --locked
fi
echo "LOCK_ACQUIRED $(date -u +%FT%TZ)"
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5)
[ "$FREE" -ge 25600 ] || { echo "GPU5 free ${FREE} MiB < 25 GiB; abort"; exit 3; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TMPDIR=$D/tmp
mkdir -p "$D/tmp"
cd "$B" || exit 1
ok=1
for MODE in sample10 zero1 mean8; do
  KEY=e5smoke-$MODE
  echo "START $MODE $(date -u +%FT%TZ)"
  E5_LOCK=none timeout 1800 sh "$D/run_serve_eval6.sh" 5 "$KEY" "$RUN" final "eval-e5smoke-E1-$MODE-hold100" "$PORT" 100 .25 "$MODE" &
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
    nvidia-smi -i 5 --query-gpu=memory.used,memory.free --format=csv,noheader
  else
    ok=0
  fi
  kill -TERM $SPID 2>/dev/null
  for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
  for i in $(seq 1 15); do ss -ltn | grep -q "[:.]$PORT " || break; sleep 2; done
  echo "STOPPED $MODE $(date -u +%FT%TZ) port_open=$(ss -ltn | grep -c "[:.]$PORT ")"
done
echo "EQUIVALENCE $(date -u +%FT%TZ)"
CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  timeout 3000 $PY "$D/e5_equivalence.py" --output "$O/equivalence.json" \
  --ws sample10=$O/ws_sample10.npz zero1=$O/ws_zero1.npz mean8=$O/ws_mean8.npz || ok=0
echo "SMOKE_DONE ok=$ok $(date -u +%FT%TZ)"
