#!/bin/sh
# run_serve_molmo_eval.sh -- evaluation-only launcher for serve_molmo.py (MolmoAct2-E1), 2026-10-20. Localhost only
# (serve_molmo binds 127.0.0.1); never routed through the public gateway or tunnel. Prepared by the molmo_eval task;
# started only by queue_aliyun_molmo.sh (which the main session launches).
# usage: run_serve_molmo_eval.sh GPU KEY CHECKPOINT_DIR POLICY_ID PORT MODE DTYPE DONE_HOLD
#   GPU        4 (default of the queue) or 7
#   MODE       mean8 | sample           DTYPE  fp32-amp | bf16 | fp32
#   e.g. sh run_serve_molmo_eval.sh 4 v007-molmo-e1-006000-mean8-fp32amp \
#          /nvme4/tower-challenge-training/molmoact2_20261020/runs/molmo_e1_lora_b16_s42_20261020/checkpoints/006000 \
#          eval-molmo-E1-006000-fp32amp-hold100-camfix-mean8 9391 mean8 fp32-amp 100
# Guards (refuse: exit 3; bad argument: exit 2):
#   GPU0-3, 5, 6 always refused (MT v2 / precision training, F1, production). GPU4: the training unit tower-molmo-e1
#   must not be active and GPU4 must have no compute process. GPU7: the production e2hc and other servers are never
#   touched; only the free-memory rule below applies.
#   Free memory on the GPU >= 40 GiB (fp32-amp / fp32) or >= 24 GiB (bf16) (fp32-amp measured: 20.3 GiB weights,
#   25.3 GiB peak after warm-up, 2026-10-20 smoke). Port must not be listening. Checkpoint must contain
#   pretrained_model/{config.json,model.safetensors}.
# Lock: EXCLUSIVE non-blocking flock on evaluation/precision_20261019/gpu<N>.lock (existing files; never created here)
#   for the server's whole life: taken on fd 9 by this shell and inherited by the python it execs (same PID).
#   Stopping that PID (systemctl stop of the unit) releases it.
# MOLMO_DRY_RUN=1: every check (lock probed, not held), print the command, start nothing.
# Logs: eval/v007/serve/KEY.log. serve_molmo.py itself writes its frozen manifest to serve/manifests/KEY_manifest.json
#   and its passive obslog to serve/obslog/KEY.jsonl (its own design; new files only).
set -u
[ $# -eq 8 ] || { echo "usage: $0 GPU KEY CHECKPOINT_DIR POLICY_ID PORT MODE DTYPE DONE_HOLD" >&2; exit 2; }
GPU=$1; KEY=$2; CK=$3; PID=$4; PORT=$5; MODE=$6; DTYPE=$7; HOLD=$8
B=/nvme4/tower-challenge-training
W=$B/molmoact2_20261020
EV=$W/eval/v007
LOCKDIR=$B/evaluation/precision_20261019
case "$MODE" in mean8|sample) ;; *) echo "REFUSED bad mode $MODE" >&2; exit 2;; esac
case "$DTYPE" in fp32-amp|fp32) NEED=40960;; bf16) NEED=24576;; *) echo "REFUSED bad dtype $DTYPE" >&2; exit 2;; esac
case "$PORT" in ''|*[!0-9]*) echo "REFUSED bad port $PORT" >&2; exit 2;; esac
case "$HOLD" in ''|*[!0-9]*) echo "REFUSED bad done-hold $HOLD" >&2; exit 2;; esac
case "$KEY" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad key $KEY" >&2; exit 2;; esac
case "$PID" in ''|dryrun-*|*[!A-Za-z0-9._-]*) echo "REFUSED bad policy id $PID" >&2; exit 2;; esac
[ -f "$CK/pretrained_model/config.json" ] && [ -f "$CK/pretrained_model/model.safetensors" ] || {
  echo "REFUSED no lerobot checkpoint at $CK" >&2; exit 2; }
case "$GPU" in
  4) BUS=00000001:09:00.0
     if systemctl is-active --quiet tower-molmo-e1; then echo "REFUSED GPU4: training unit tower-molmo-e1 is active" >&2; exit 3; fi;;
  7) BUS=00000001:C7:00.0;;
  *) echo "REFUSED GPU$GPU: only GPU4 (after tower-molmo-e1) or GPU7 headroom" >&2; exit 3;;
esac
[ "$(nvidia-smi -i "$GPU" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null)" = "$BUS" ] || {
  echo "REFUSED GPU$GPU bus id mismatch" >&2; exit 3; }
if [ "$GPU" = 4 ] && nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -qi "$BUS"; then
  echo "REFUSED GPU4: a compute process is present" >&2; exit 3
fi
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
case "$FREE" in ''|*[!0-9]*) echo "REFUSED GPU$GPU: nvidia-smi failed" >&2; exit 3;; esac
[ "$FREE" -ge "$NEED" ] || { echo "REFUSED GPU$GPU: ${FREE} MiB free, needs ${NEED} MiB" >&2; exit 3; }
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening" >&2; exit 3; fi
LOCK=$LOCKDIR/gpu$GPU.lock
[ -e "$LOCK" ] || { echo "REFUSED lock file $LOCK does not exist (not created here)" >&2; exit 3; }
CMD="$W/venv/bin/python -u $W/serve/serve_molmo.py --key $KEY --checkpoint $CK --policy-id $PID --port $PORT --gpu $GPU --inference-mode $MODE --serve-dtype $DTYPE --done-hold $HOLD"
if [ "${MOLMO_DRY_RUN:-0}" = 1 ]; then
  flock -n "$LOCK" true || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
  echo "DRY_RUN_OK GPU=$GPU free_mib=$FREE need_mib=$NEED lock=$LOCK cmd: $CMD"
  exit 0
fi
exec 9<"$LOCK" || { echo "REFUSED cannot open $LOCK" >&2; exit 3; }
flock -n 9 || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
mkdir -p "$EV/serve"
. "$W/scripts/env.sh"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
echo "LAUNCH $(date -u +%FT%TZ) pid=$$ GPU=$GPU free_mib=$FREE lock=$LOCK mode=$MODE dtype=$DTYPE port=$PORT ck=$CK" >> "$EV/serve/$KEY.log"
# shellcheck disable=SC2086
exec $CMD >> "$EV/serve/$KEY.log" 2>&1
