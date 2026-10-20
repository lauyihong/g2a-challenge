#!/bin/sh
# run_tests_gpu7.sh -- short GPU7 tests of serve_mt2.py (test 2 + 3), in GPU7 headroom only, never touching the
# production services there. Holds an EXCLUSIVE flock on evaluation/precision_20261019/gpu7b.lock (the test-job lock,
# separate from gpu7.lock held by the E6/AUX eval server) for the whole sequence; the test server inherits it.
# usage: run_tests_gpu7.sh TAG [RUN] [PORT]
#   1. test_mt2_parity.py on GPU7 (MEM .30): G0-G3 vs train_mt_v2.py's own code, writes tests/wire_reference_TAG.npz
#   2. run_serve_mt2.sh 7 test-mt2-TAG RUN final test-mt2-TAG PORT .25 mean8 test_track_task123_local.json (localhost)
#   3. test_mt2_protocol.py against it (greeting, variants, reset, illegal variant, concurrency, wire parity, latency)
#   4. stops the test server (SIGTERM, bounded wait)
# The lock is waited for (bounded, WAIT_LOCK_S, default 5400 s: other sessions' test jobs use the same lock). Each GPU
# step starts only once nvidia-smi shows >= 35840 MiB free on GPU7 (polled <= 20 min). Bounded: parity <= 60 min,
# server READY <= 15 min, protocol <= 30 min. Logs/results: tests/*TAG*.
set -u
TAG=$1; RUN=${2:-pi05mt2_t123_events_s42_stage1_20261019}; PORT=${3:-9288}
case "$TAG" in ''|*[!A-Za-z0-9._-]*) echo "bad tag" >&2; exit 2;; esac
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt2_20261020
LOCK=$B/evaluation/precision_20261019/gpu7b.lock
PY=$B/comparison/vendor/openpi/.venv/bin/python
LOG=$D/tests/run_tests_$TAG.log
mkdir -p "$D/tests" "$D/tmp"
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
free7(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 7; }
need_free(){ # bounded: up to 20 min of 30 s polls for >= 35840 MiB free on GPU7
  for i in $(seq 1 40); do f=$(free7); [ "$f" -ge 35840 ] && { log "GPU7 free $f MiB before $1"; return 0; }; sleep 30; done
  log "REFUSED: GPU7 has $f MiB free (< 35840) before $1 after 20 min"; return 3; }
[ -e "$LOCK" ] || : > "$LOCK"
exec 9<"$LOCK" || exit 3
log "waiting (<= ${WAIT_LOCK_S:-5400} s) for $LOCK"
flock -w "${WAIT_LOCK_S:-5400}" 9 || { log "REFUSED: $LOCK busy for ${WAIT_LOCK_S:-5400} s"; exit 3; }
cd "$D" || exit 1
export CUDA_VISIBLE_DEVICES=7 CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
unset JAX_COMPILATION_CACHE_DIR MT2_CPU_TEST
log "START tag=$TAG run=$RUN port=$PORT pid=$$"
need_free parity || exit 3
XLA_PYTHON_CLIENT_MEM_FRACTION=.30 timeout 3600 nice -n 5 "$PY" -u test_mt2_parity.py --run "$B/comparison_mt/runs/$RUN" --tag "$TAG" \
  > "tests/parity_$TAG.log" 2>&1
rc=$?; log "parity rc=$rc: $(grep '^MT2_PARITY' "tests/parity_$TAG.log" | cut -c1-600)"
[ -f "tests/wire_reference_$TAG.npz" ] || { log "no wire reference; stopping"; exit 4; }
need_free server || exit 3
KEY=test-mt2-$TAG
MT2_GPU7_LOCK=none sh "$D/run_serve_mt2.sh" 7 "$KEY" "$RUN" final "$KEY" "$PORT" .25 mean8 "$D/test_track_task123_local.json" &
SPID=$!
log "server pid $SPID (key $KEY)"
ok=0
for i in $(seq 1 90); do
  if grep -q "^READY_LOCALHOST $PORT " "serve/$KEY.log" 2>/dev/null; then ok=1; break; fi
  kill -0 "$SPID" 2>/dev/null || break
  sleep 10
done
if [ $ok = 1 ]; then
  log "$(grep "^READY_LOCALHOST $PORT " "serve/$KEY.log" | tail -n 1)"
  log "GPU7 free $(free7) MiB with the test server up"
  timeout 1800 "$PY" -u test_mt2_protocol.py --port "$PORT" --track "$D/test_track_task123_local.json" \
    --manifest "serve/${KEY}_manifest.json" --mode mean8 --reference "tests/wire_reference_$TAG.npz" \
    --output "tests/protocol_$TAG.json" > "tests/protocol_$TAG.log" 2>&1
  prc=$?; log "protocol rc=$prc: $(grep '^MT2_PROTOCOL_CHECK' "tests/protocol_$TAG.log" | cut -c1-900)"
else
  log "server not READY; last lines: $(tail -n 5 "serve/$KEY.log" | tr '\n' ' ' | cut -c1-600)"
fi
kill -TERM "$SPID" 2>/dev/null
for i in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
kill -0 "$SPID" 2>/dev/null && { log "server still alive after 60 s; SIGKILL"; kill -KILL "$SPID"; }
for i in $(seq 1 15); do ss -ltn | grep -q "[:.]$PORT " || break; sleep 2; done
log "END server stopped; port $PORT $(ss -ltn | grep -q "[:.]$PORT " && echo STILL-LISTENING || echo free); GPU7 free $(free7) MiB"
