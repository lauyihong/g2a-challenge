#!/bin/bash
# Frozen-identity check of serve_molmo.py on a TEST-ONLY checkpoint (2026-10-20). Uses a key whose manifest an earlier
# smoke run already froze:
#   1. same key, same arguments      -> must reach READY with the frozen identity (then stopped);
#   2. same key, --inference-mode changed -> must refuse to start ('Frozen candidate changed'), never READY.
# Usage: KEY=<frozen key> POLICY=<its policy id> CKPT=<checkpoint dir> MODE=<frozen mode> GPU=4 PORT=9391 bash restart_check.sh
set -u -o pipefail
W=/nvme4/tower-challenge-training/molmoact2_20261020
D=$W/serve
PY=$W/venv/bin/python
: "${KEY:?}" "${POLICY:?}" "${CKPT:?}" "${MODE:?}"
GPU=${GPU:-4}
PORT=${PORT:-9391}
OTHER=$([ "$MODE" = mean8 ] && echo sample || echo mean8)
M=$D/manifests/${KEY}_manifest.json
[ -f "$M" ] || { echo "REFUSED: no frozen manifest $M"; exit 2; }
if [ "$GPU" != cpu ] && [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then echo "REFUSED GPU$GPU busy"; exit 4; fi
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening"; exit 3; fi
. "$W/scripts/env.sh"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
FROZEN=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['artifact_identity'])" "$M")
SUM=$(sha256sum "$M" | cut -c1-64)
echo "FROZEN $FROZEN manifest_sha256=$SUM"
run() {   # $1 tag, $2 inference mode
  local log=$D/logs/restart_${KEY}_$1.log
  timeout --signal=TERM 1500 "$PY" "$D/serve_molmo.py" --key "$KEY" --checkpoint "$CKPT" --policy-id "$POLICY" --port "$PORT" \
    --gpu "$GPU" --inference-mode "$2" --serve-dtype bf16 --done-hold 100 > "$log" 2>&1 &
  local pid=$! ready=0
  for i in $(seq 1 120); do
    if grep -q "READY_LOCALHOST $PORT" "$log"; then ready=1; break; fi
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  kill -TERM $pid 2>/dev/null
  for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 2; done
  echo "RUN $1 mode=$2 ready=$ready identity_line=$(grep -m1 '^IDENTITY' "$log" | cut -c1-90) refusal=$(grep -c 'Frozen candidate changed' "$log")"
}
run same "$MODE"
run changed "$OTHER"
echo "MANIFEST_UNCHANGED=$([ "$(sha256sum "$M" | cut -c1-64)" = "$SUM" ] && echo 1 || echo 0) port_open=$(ss -ltn | grep -c "[:.]$PORT ")"
