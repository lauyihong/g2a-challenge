#!/bin/bash
# Start the compiled Task5 program endpoint (rax-t5-20261026; derived from rax-policy-20261024 shim/start_endpoint.sh) on
# Aliyun as a transient systemd unit. CPU only (CUDA_VISIBLE_DEVICES empty). Listens on 127.0.0.1 only; no route is added
# (routes are the user's step).
# usage: bash start_endpoint_t5.sh KEY POLICY_ID PORT BUNDLE_DIR TRACK_JSON [--dry-run]
#   KEY        manifest / obslog name (shim/serve/<KEY>_manifest.json); unit tower-rax-<KEY>
#   TRACK_JSON the OFFICIAL Task5 30 Hz track.json (synthetic tracks are refused)
set -euo pipefail
KEY=$1; PID=$2; PORT=$3; BUNDLE=$(readlink -f $4); TRACK=$(readlink -f $5); DRY=${6:-}
RP=/nvme4/tower-challenge-training/rax_t5_20261026
PY=/nvme4/tower-challenge-training/.venv/bin/python
UNIT=tower-rax-$KEY
[[ $KEY =~ ^[A-Za-z0-9_.-]{1,64}$ ]] || { echo "bad key"; exit 2; }
[[ $PORT =~ ^9[4-9][0-9][0-9]$ ]] || { echo "port must be 9400-9999"; exit 2; }
if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "port $PORT busy"; exit 2; fi
systemctl is-active --quiet $UNIT && { echo "$UNIT already active"; exit 2; }
TSHA=$(sha256sum $TRACK | cut -c1-64)
CMD="$PY -I -B $RP/shim/serve_program_t5.py --key $KEY --policy-id $PID --port $PORT --bundle $BUNDLE --track $TRACK --track-sha $TSHA"
echo "unit: $UNIT"; echo "cmd:  $CMD"
[ "$DRY" = "--dry-run" ] && exit 0
systemd-run --unit=$UNIT --description="RAX-lite compiled Task5 program endpoint ($PID, CPU only)" \
  --property=Restart=on-failure --property=Nice=5 --property=LimitNOFILE=65536 \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=4 \
  --property=WorkingDirectory=$RP $CMD
for i in $(seq 1 60); do
  journalctl -u $UNIT --no-pager -n 50 | grep -q READY_LOCALHOST && break; sleep 1
done
journalctl -u $UNIT --no-pager -n 5
