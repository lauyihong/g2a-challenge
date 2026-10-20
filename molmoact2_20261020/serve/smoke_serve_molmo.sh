#!/bin/bash
# Smoke test of serve_molmo.py (2026-10-20). For each MODE in turn, on 127.0.0.1:PORT:
#   serve_molmo.py (timeout-bounded) -> wait READY (bounded) -> local_protocol_check.py (evaluation/pi05_v2_20261013)
#   -> episode_check.py (deployment/task32_v4_20261016) -> tests/latency_probe.py -> stop the server this script started
#   (its own PID only).
# Run detached:  setsid nohup bash smoke_serve_molmo.sh > logs/smoke_<tag>.out 2>&1 < /dev/null &
# Settings (env):
#   GPU    4 (default) or cpu. GPU4 must have no compute process at the start and before every mode.
#   PORT   default 9391
#   MODES  default "mean8 sample"
#   DTYPE  default bf16
#   TAG    default UTC stamp
#   SERVE  default "--dryrun"; or "--checkpoint <dir>"
#   PREFIX policy_id prefix; default dryrun-molmo-e1
# Only the checkers' inputs are synthetic; nothing here is an evaluation result.
set -u -o pipefail
B=/nvme4/tower-challenge-training
W=$B/molmoact2_20261020
D=$W/serve
PY=$W/venv/bin/python
PYCHECK=$B/comparison/vendor/openpi/.venv/bin/python     # the interpreter the E5 smoke used for the same checkers
RUN_FOR_CHECK=pi05v3_G_events_s42_cont7500_lr5e6_20261015   # episode_check.py loads only its action_scale (unused in events mode)
GPU=${GPU:-4}
PORT=${PORT:-9391}
MODES=${MODES:-mean8 sample}
DTYPE=${DTYPE:-bf16}
TAG=${TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
SERVE=${SERVE:---dryrun}
PREFIX=${PREFIX:-dryrun-molmo-e1}
O=$D/smoke/$TAG
case "$TAG" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad tag $TAG"; exit 2;; esac
case "$GPU" in 4|7|cpu) ;; *) echo "REFUSED GPU $GPU"; exit 2;; esac
[ -e "$O" ] && { echo "REFUSED $O exists"; exit 3; }
gpu_free() {
  [ "$GPU" = cpu ] && return 0
  local apps
  apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1) || { echo "nvidia-smi failed: $apps"; return 1; }
  if [ -n "$apps" ]; then echo "GPU$GPU busy: $apps"; return 1; fi
  return 0
}
gpu_free || exit 4
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening"; exit 3; fi
mkdir -p "$O" "$D/logs"
. "$W/scripts/env.sh"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
echo "SMOKE_START $(date -u +%FT%TZ) GPU=$GPU PORT=$PORT MODES=$MODES DTYPE=$DTYPE SERVE=$SERVE tag=$TAG"
ok=1
for MODE in $MODES; do
  KEY=smoke-$TAG-$MODE-$DTYPE
  POLICY=$PREFIX-$MODE-$DTYPE-hold100
  gpu_free || { ok=0; echo "SKIP $MODE: GPU not free"; continue; }
  echo "START $MODE $(date -u +%FT%TZ)"
  # shellcheck disable=SC2086
  timeout --signal=TERM 3000 "$PY" "$D/serve_molmo.py" --key "$KEY" $SERVE --policy-id "$POLICY" --port "$PORT" --gpu "$GPU" \
    --inference-mode "$MODE" --serve-dtype "$DTYPE" --done-hold 100 > "$D/logs/$KEY.log" 2>&1 &
  SPID=$!
  ready=0
  for i in $(seq 1 180); do
    if grep -q "READY_LOCALHOST $PORT" "$D/logs/$KEY.log" 2>/dev/null; then ready=1; break; fi
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  echo "READY=$ready $MODE $(date -u +%FT%TZ)"; grep -E "TRAIN_SPLIT|MODEL_LOADED|IDENTITY|WARM|READY" "$D/logs/$KEY.log" | cut -c1-600
  if [ $ready = 1 ]; then
    [ "$GPU" != cpu ] && nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader
    timeout 900 "$PYCHECK" "$B/evaluation/pi05_v2_20261013/local_protocol_check.py" --port "$PORT" --output "$O/protocol_check_$MODE.json" | tail -c 700 || ok=0
    timeout 1200 "$PYCHECK" "$B/deployment/task32_v4_20261016/episode_check.py" --port "$PORT" --run "$RUN_FOR_CHECK" \
      --obslog "$D/obslog/$KEY.jsonl" --output "$O/episode_check_$MODE.json" | tail -c 400 || ok=0
    timeout 1200 "$PY" "$D/tests/latency_probe.py" --port "$PORT" --n 10 --output "$O/latency_$MODE.json" | tail -c 1200 || ok=0
    [ "$GPU" != cpu ] && nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader
  else
    ok=0; tail -n 30 "$D/logs/$KEY.log"
  fi
  kill -TERM $SPID 2>/dev/null
  for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
  for i in $(seq 1 15); do ss -ltn | grep -q "[:.]$PORT " || break; sleep 2; done
  echo "STOPPED $MODE $(date -u +%FT%TZ) alive=$(kill -0 $SPID 2>/dev/null && echo 1 || echo 0) port_open=$(ss -ltn | grep -c "[:.]$PORT ")"
done
echo "SMOKE_DONE ok=$ok $(date -u +%FT%TZ)"
