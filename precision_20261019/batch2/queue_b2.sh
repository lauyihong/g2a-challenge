#!/bin/bash
# Placement-precision batch 2 queue (2026-10-20). Waits (bounded) for the MT v2 stage-2 unit tower-mt2-main2 to end,
# requires the stage-2 run to have completed (complete.json: ok, steps == planned_steps, not stopped early), waits
# (bounded) for GPU0-3 to be idle, then starts the four batch-2 runs as transient systemd units, one per GPU:
#   tower-prec-b2-auxe6   GPU0   launch_auxe6.sh 0    E6 + AUX-src combined
#   tower-prec-b2-e1twin  GPU1   launch_e1twin.sh 1   E1 twin, data seed 43
#   tower-prec-b2-auxr07  GPU2   launch_auxr07.sh 2   AUX-src, beta x2 (ratio 0.70)
#   tower-prec-b2-e6s43   GPU3   launch_e6s43.sh 3    E6, data seed 43
# Unit body: /bin/sh -c "cd /nvme4/tower-challenge-training && exec /bin/bash <batch2>/launch_<v>.sh <gpu>" (this systemd
# has no --working-directory). Each launcher re-checks its GPU (0-3 only, no compute process, < 1 GiB used), the run
# directory and its lock, and refuses otherwise. Nothing else is touched (systemctl is used read-only on other units).
# Intended to run as the unit tower-prec-b2-queue (started by the main session). Log: batch2/logs/queue_b2.log.
# Exit: 0 = four units active 120 s after start; 3 = a wait limit was reached (main2 still active / GPUs busy; nothing
# started); 4 = MT v2 stage 2 did not complete (nothing started: the main session decides); 5 = a unit is not active
# after start or a start failed (see log); 2 = a unit name is already taken (nothing started).
# Bounds: main2 wait <= B2_WAIT_MAX_S (default 43200 s = 12 h); GPU idle wait <= 1800 s; 30 s polls.
# Test hooks, honoured only with B2_DRY_RUN=1: B2_WAIT_UNIT, B2_MT2_RUN, B2_NVIDIA_SMI, B2_POLL_S, B2_LOG, B2_GPU_WAIT_S,
# B2_WAIT_MAX_S (the latter also outside dry runs). A dry run prints the systemd-run commands and runs each launcher with
# B2_DRY_RUN=1 instead of starting units.
set -u
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/batch2
PY=$B/comparison/vendor/openpi/.venv/bin/python
DRY=${B2_DRY_RUN:-0}
UNIT=tower-mt2-main2
MTRUN=$B/comparison_mt/runs/pi05mt2_t123_events_s42_stage2_20261019
NVSMI=nvidia-smi
POLL=30
LOG=$D/logs/queue_b2.log
WAIT_MAX=${B2_WAIT_MAX_S:-43200}
GPU_WAIT=1800
if [ "$DRY" = 1 ]; then
  UNIT=${B2_WAIT_UNIT:-$UNIT}; MTRUN=${B2_MT2_RUN:-$MTRUN}; NVSMI=${B2_NVIDIA_SMI:-$NVSMI}
  POLL=${B2_POLL_S:-$POLL}; LOG=${B2_LOG:-$D/scratch/queue_b2_dry.log}; GPU_WAIT=${B2_GPU_WAIT_S:-$GPU_WAIT}
else
  for v in B2_WAIT_UNIT B2_MT2_RUN B2_NVIDIA_SMI B2_POLL_S B2_LOG B2_GPU_WAIT_S; do
    [ -z "$(eval echo \${$v:-})" ] || { echo "queue_b2.sh: $v is a test hook (needs B2_DRY_RUN=1); refusing" >&2; exit 2; }
  done
fi
case "$WAIT_MAX" in ''|*[!0-9]*) echo "queue_b2.sh: bad B2_WAIT_MAX_S" >&2; exit 2 ;; esac
PLAN="auxe6:0 e1twin:1 auxr07:2 e6s43:3"
mkdir -p "$(dirname "$LOG")" "$D/logs" "$D/tmp"

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

describe() {
  case "$1" in
    auxe6)  echo "Precision batch2 auxe6: E6 relabelled data + AUX-src beta auto 0.35, data seed 42 (local training only)" ;;
    e1twin) echo "Precision batch2 e1twin: E1 recipe, data seed 43 (local training only)" ;;
    auxr07) echo "Precision batch2 auxr07: AUX-src beta 2x reference (ratio 0.70), data seed 42 (local training only)" ;;
    e6s43)  echo "Precision batch2 e6s43: E6 relabelled data, data seed 43 (local training only)" ;;
  esac
}

gpus_idle() {   # 0 if GPU0-3 all have no compute process and < 1024 MiB used
  local apps g uuid used
  apps=$("$NVSMI" --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ') || return 1
  for g in 0 1 2 3; do
    uuid=$("$NVSMI" --query-gpu=uuid --format=csv,noheader -i "$g" | tr -d ' ') || return 1
    [ -n "$uuid" ] || return 1
    if printf '%s\n' "$apps" | grep -qx "$uuid"; then return 1; fi
    used=$("$NVSMI" --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
    case "$used" in ''|*[!0-9]*) return 1 ;; esac
    [ "$used" -lt 1024 ] || return 1
  done
  return 0
}

log "queue_b2 start (dry=$DRY): waiting for $UNIT to end (<= ${WAIT_MAX} s), then $MTRUN/complete.json, then GPU0-3 idle; plan: $PLAN"

# 1) the MT v2 stage-2 unit must end
n=0; max=$(( WAIT_MAX / POLL + 1 ))
while systemctl is-active -q "$UNIT"; do
  n=$((n + 1))
  if [ "$n" -gt "$max" ]; then log "WAIT_LIMIT: $UNIT still active after ${WAIT_MAX} s; nothing started"; exit 3; fi
  sleep "$POLL"
done
log "$UNIT is not active ($(systemctl is-active "$UNIT" 2>/dev/null))"

# 2) the stage-2 run must have completed
if ! "$PY" - "$MTRUN/complete.json" >> "$LOG" 2>&1 <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
keys = ('ok', 'steps', 'planned_steps', 'stopped_early', 'schedule_completed', 'final_checkpoint_saved')
ok = c.get('ok') is True and c.get('steps') == c.get('planned_steps') and not c.get('stopped_early') and c.get('final_checkpoint_saved', True) is not False
print('MT2_COMPLETE_CHECK', 'PASS' if ok else 'FAIL', json.dumps({k: c.get(k) for k in keys}))
sys.exit(0 if ok else 1)
EOF
then
  log "MT2_NOT_COMPLETE: $MTRUN/complete.json missing or not a full completed run; nothing started (main session decides)"
  exit 4
fi

# 3) GPU0-3 idle (MT v2 processes gone)
n=0; max=$(( GPU_WAIT / POLL + 1 ))
until gpus_idle; do
  n=$((n + 1))
  if [ "$n" -gt "$max" ]; then log "WAIT_LIMIT: GPU0-3 not idle ${GPU_WAIT} s after $UNIT ended; nothing started"; exit 3; fi
  sleep "$POLL"
done
log "GPU0-3 idle"

# 4) unit names must be free
for item in $PLAN; do
  v=${item%%:*}; u=tower-prec-b2-$v
  st=$(systemctl show "$u" -p LoadState --value 2>/dev/null)
  if systemctl is-active -q "$u" || systemctl is-failed -q "$u" || { [ -n "$st" ] && [ "$st" != not-found ]; }; then
    log "UNIT_EXISTS: $u (LoadState=$st, $(systemctl is-active "$u" 2>/dev/null)); nothing started (reset-failed / check by hand)"
    exit 2
  fi
done

# 5) start the four units
rc=0
for item in $PLAN; do
  v=${item%%:*}; g=${item##*:}; u=tower-prec-b2-$v
  body="cd $B && exec /bin/bash $D/launch_$v.sh $g"
  if [ "$DRY" = 1 ]; then
    log "DRY systemd-run --unit $u --description \"$(describe "$v")\" /bin/sh -c \"$body\""
    B2_DRY_RUN=1 B2_NVIDIA_SMI="$NVSMI" /bin/bash "$D/launch_$v.sh" "$g" >> "$LOG" 2>&1 || { log "DRY launcher $v GPU$g refused (rc $?)"; rc=5; }
    continue
  fi
  if systemd-run --unit "$u" --description "$(describe "$v")" /bin/sh -c "$body" >> "$LOG" 2>&1; then
    log "started $u on GPU$g"
  else
    log "START_FAILED $u on GPU$g"; rc=5
  fi
  sleep 15
done
[ "$DRY" = 1 ] && { log "dry run done rc=$rc"; exit "$rc"; }

# 6) all four must still be active 120 s later (step-1 checks of the AUX runs come later; see the run logs)
sleep 120
for item in $PLAN; do
  v=${item%%:*}; g=${item##*:}; u=tower-prec-b2-$v
  name=$(cd "$B" && "$PY" "$D/train_b2.py" --variant "$v" --print-name 2>/dev/null)
  if systemctl is-active -q "$u"; then
    log "ACTIVE $u GPU$g run $D/runs/$name"
  else
    log "NOT_ACTIVE $u GPU$g ($(systemctl is-active "$u" 2>/dev/null)); log $D/logs/$name.log:"
    tail -5 "$D/logs/$name.log" >> "$LOG" 2>/dev/null
    rc=5
  fi
done
log "queue_b2 done rc=$rc"
exit "$rc"
