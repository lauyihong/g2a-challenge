#!/bin/bash
# queue_aliyun_mt2v007.sh -- v007 Task3-2 round for the MT v2 multi-task model (serve_mt2.py, mean8), Aliyun side.
# Evaluation-only endpoint on 127.0.0.1, never routed through the gateway or the public tunnel. Local replica
# evaluation; NOT an official score. PREPARED 2026-10-20; started only by the main session.
# Modelled on evaluation/precision_20261019/e5/v007_e6aux/queue_aliyun_e6aux.sh (not edited).
#
# usage: queue_aliyun_mt2v007.sh [GPU] [MEM] [STAGE]
#   GPU    7 (default: headroom next to e2hc, never touched; the server takes gpu7.lock once the E6/AUX server has
#          released it) or 0|1|2|3 (only when idle; the user tentatively assigned GPU0-3 to the precision experiments
#          after MT v2, so the main session decides)
#   MEM    XLA_PYTHON_CLIENT_MEM_FRACTION of the server (default .25; GPU7 <= .30)
#   STAGE  auto (default: stage-2 final if that run is complete when the server starts, else stage-1 final) | stage2 | stage1
# 1. Waits (bounded, 40 h, 100 s polls) for AutoDL precision_20261019/e6aux_v007/state/CHAIN2_DONE.
# 2. Waits (bounded, 30 min) until the E6/AUX server units are inactive (tower-eval-e6aux-e6mean8 / -auxmean8, stopped
#    by their own queue after CHAIN2_DONE) and, on GPU7, gpu7.lock is free.
# 3. Reverse tunnel, own unit tower-eval-mt2v007-tunnel, via the unchanged
#    evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh: AutoDL 127.0.0.1:18814 -> 9285 only (9286 is the F1 eval server of another session).
#    (no second forward).
# 4. Server, own unit tower-eval-mt2v007-mean8: run_serve_mt2.sh GPU v007-mt2-<s2|s1>-mean8 <run> final
#    eval-pi05-MT2-<s2|s1>final-camfix-mean8 9285 MEM mean8 (official Task3-2 10 Hz track, the one v007 sends).
#    Its guards are re-tried for up to 2 h (e.g. GPU7 below 35 GiB free while another session tests there).
# 5. Waits (bounded, 30 h) for AutoDL mt2_v007_20261020/state/MT2_DONE, then stops its own server and tunnel units.
# Touches only the units it creates. e2hc, the E6/AUX units, every other unit/service, the gateway, the public tunnel
# and routes are never touched. Bounded loops only.
# Start (detached; main session only):
#   systemd-run --unit=tower-eval-mt2v007-queue --collect /bin/bash <this file> [GPU] [MEM] [STAGE]
# Read-only pre-launch self-test (prints, starts nothing, no log): MT2_QUEUE_SELFTEST=1 bash <this file> [GPU] [MEM]
# Log: deployment/task_mt2_20261020/v007/logs/queue.log; launcher output logs/launch_<KEY>.out;
#      server log deployment/task_mt2_20261020/serve/<KEY>.log (written by run_serve_mt2.sh).
set -u
GPU=${1:-7}; MEM=${2:-.25}; STAGE=${3:-auto}
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt2_20261020
V=$D/v007
TUN=$B/evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh
GPU7LOCK=$B/evaluation/precision_20261019/gpu7.lock
PYC=$B/comparison/vendor/openpi/.venv/bin/python
E6Q=/root/autodl-tmp/tower_sim/precision_20261019/e6aux_v007/state
AQ=/root/autodl-tmp/tower_sim/mt2_v007_20261020/state
S1=pi05mt2_t123_events_s42_stage1_20261019; S2=pi05mt2_t123_events_s42_stage2_20261019
UT=tower-eval-mt2v007-tunnel; US=tower-eval-mt2v007-mean8; PORT=9285; PORT2=9286
LOG=$V/logs/queue.log
mkdir -p "$V/logs"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case "$GPU" in 7|0|1|2|3) ;; *) log "REFUSED bad GPU $GPU"; exit 2;; esac
case "$STAGE" in auto|stage1|stage2) ;; *) log "REFUSED bad STAGE $STAGE"; exit 2;; esac
autodl(){ ssh -p 17157 -i /root/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 \
          -o ServerAliveCountMax=2 root@connect.westd.seetacloud.com "$@" 2>/dev/null < /dev/null; }
run_complete(){ # run name -> 0 when complete.json ok and the final params checkpoint exists
  "$PYC" -I -B -c 'import json, os, sys
r = "/nvme4/tower-challenge-training/comparison_mt/runs/" + sys.argv[1]
try:
    c = json.load(open(r + "/complete.json")); m = json.load(open(r + "/final_metrics.json")); cfg = json.load(open(r + "/config.json"))
except Exception:
    sys.exit(1)
ok = (c.get("ok") and c.get("schedule_completed") and not c.get("stopped_early") and c.get("steps") == cfg.get("steps") == m.get("step")
      and os.path.isdir(r + "/checkpoints/%d/params" % m["step"]) and cfg.get("phase_input") == "events")
sys.exit(0 if ok else 1)' "$1"; }
stop_unit(){ # unit [port]
  local i
  if systemctl is-active --quiet "$1"; then systemctl stop "$1" >> "$LOG" 2>&1; log "stopped own unit $1"; else log "own unit $1 not active"; fi
  if [ -n "${2:-}" ]; then for i in $(seq 1 24); do ss -ltn | grep -q "[:.]$2 " || break; sleep 5; done; fi
}

if [ "${MT2_QUEUE_SELFTEST:-0}" = 1 ]; then   # read-only pre-launch check: prints to stdout, writes no log, starts nothing
  for r in $S1 $S2; do run_complete "$r" && echo "SELFTEST run_complete $r: yes" || echo "SELFTEST run_complete $r: no"; done
  autodl "test -d /root/autodl-tmp/tower_sim" && echo "SELFTEST autodl ssh: ok" || echo "SELFTEST autodl ssh: FAILED"
  autodl "test -e $E6Q/CHAIN2_DONE" && echo "SELFTEST E6/AUX CHAIN2_DONE: present" || echo "SELFTEST E6/AUX CHAIN2_DONE: absent"
  autodl "test -f ${AQ%/state}/queue_autodl_mt2v007.sh" && echo "SELFTEST AutoDL queue staged: yes" || echo "SELFTEST AutoDL queue staged: no"
  for u in $UT $US tower-eval-e6aux-e6mean8 tower-eval-e6aux-auxmean8; do echo "SELFTEST unit $u: $(systemctl is-active "$u")"; done
  for r in $S1 $S2; do
    SGx=s1; [ "$r" = "$S2" ] && SGx=s2
    out=$(MT2_DRY_RUN=1 sh "$D/run_serve_mt2.sh" "$GPU" "v007-mt2-$SGx-mean8" "$r" final "eval-pi05-MT2-${SGx}final-camfix-mean8" "$PORT" "$MEM" mean8 2>&1)
    echo "SELFTEST server dry-run $SGx rc=$?: $(printf '%s\n' "$out" | tail -n 1 | cut -c1-200)"
  done
  exit 0
fi
exec 8>>"$V/queue.lock"
flock -n 8 || { log "REFUSED: another queue instance holds $V/queue.lock"; exit 3; }
log "queue START pid=$$ GPU=$GPU MEM=$MEM STAGE=$STAGE"
# 1. E6/AUX round finished on AutoDL.
seen=0
for i in $(seq 1 1440); do                                    # <= 40 h
  if autodl "test -e $E6Q/CHAIN2_DONE"; then seen=1; break; fi
  [ $((i % 36)) -eq 1 ] && log "waiting for AutoDL E6/AUX state/CHAIN2_DONE (poll $i/1440)"
  sleep 100
done
[ $seen = 1 ] || { log "E6/AUX CHAIN2_DONE not seen within 40 h; nothing started"; exit 1; }
log "AutoDL E6/AUX: $(autodl "cat $E6Q/CHAIN2_DONE")"
# 2. E6/AUX server units gone; GPU7 lock free.
for i in $(seq 1 60); do                                      # <= 30 min
  a=0
  for u in tower-eval-e6aux-e6mean8 tower-eval-e6aux-auxmean8; do systemctl is-active --quiet "$u" && a=1; done
  if [ $a = 0 ] && { [ "$GPU" != 7 ] || flock -n "$GPU7LOCK" true; }; then break; fi
  sleep 30
done
[ $a = 0 ] || { log "E6/AUX server units still active after 30 min; nothing started"; exit 1; }
# 3. Tunnel.
if systemctl is-active --quiet "$UT"; then
  log "$UT already active"
else
  systemd-run --unit="$UT" --collect -p Restart=on-failure -p RestartSec=30 \
    --description="MT2 v007 eval-only reverse tunnel AutoDL 18814->$PORT" \
    /bin/sh "$TUN" 18814:$PORT >> "$LOG" 2>&1 || log "systemd-run $UT failed"
fi
sleep 10
systemctl is-active --quiet "$UT" && log "$UT active" || log "WARNING $UT not active"
# 4. Server (stage decided now; guards re-tried for up to 2 h).
started=0
for attempt in $(seq 1 24); do
  case "$STAGE" in
    stage2) RUN=$S2; SG=s2;; stage1) RUN=$S1; SG=s1;;
    auto) if run_complete "$S2"; then RUN=$S2; SG=s2; else RUN=$S1; SG=s1; fi;;
  esac
  run_complete "$RUN" || { log "run $RUN is not complete; nothing started"; break; }
  KEY=v007-mt2-$SG-mean8; ID=eval-pi05-MT2-${SG}final-camfix-mean8
  if systemctl is-active --quiet "$US"; then log "$US already active; not starting another"; break; fi
  if ! MT2_DRY_RUN=1 sh "$D/run_serve_mt2.sh" "$GPU" "$KEY" "$RUN" final "$ID" "$PORT" "$MEM" mean8 >> "$V/logs/launch_$KEY.out" 2>&1; then
    log "attempt $attempt: $KEY refused by run_serve_mt2.sh checks: $(tail -n 1 "$V/logs/launch_$KEY.out"); retry in 5 min"
    sleep 300; continue
  fi
  log "stage decision: STAGE=$STAGE -> $RUN ($SG), key $KEY, policy id $ID"
  systemd-run --unit="$US" --collect --description="MT2 v007 eval-only serve_mt2 mean8 ($RUN final camfix) 127.0.0.1:$PORT" \
    /bin/sh -c "exec /bin/sh $D/run_serve_mt2.sh $GPU $KEY $RUN final $ID $PORT $MEM mean8 >> $V/logs/launch_$KEY.out 2>&1" \
    >> "$LOG" 2>&1 || { log "systemd-run $US failed"; break; }
  log "$US started ($KEY, GPU$GPU, MEM $MEM, port $PORT)"
  for i in $(seq 1 80); do                                   # <= 20 min
    if grep -q "^READY_LOCALHOST $PORT $ID mean8 " "$D/serve/$KEY.log" 2>/dev/null; then
      log "$KEY READY (main pid $(systemctl show -p MainPID --value "$US")): $(grep "^READY_LOCALHOST $PORT " "$D/serve/$KEY.log" | tail -n 1)"
      started=1; break
    fi
    if ! systemctl is-active --quiet "$US"; then
      log "$US exited before READY; last lines:"; tail -n 5 "$V/logs/launch_$KEY.out" "$D/serve/$KEY.log" >> "$LOG" 2>&1; break
    fi
    sleep 15
  done
  [ $started = 1 ] || { log "$KEY not READY; stopping own unit $US"; stop_unit "$US" "$PORT"; }
  break
done
if [ $started = 0 ]; then
  log "server not started; the AutoDL queue aborts after its 3 h greeting timeout and writes MT2_DONE; stopping own tunnel"
  stop_unit "$UT"; log "queue END"; exit 1
fi
# 5. Wait for the AutoDL chain.
done_seen=0
for i in $(seq 1 1080); do                                    # <= 30 h
  if autodl "test -e $AQ/MT2_DONE"; then done_seen=1; log "AutoDL: $(autodl "cat $AQ/MT2_DONE")"; break; fi
  systemctl is-active --quiet "$US" || { [ $((i % 36)) -eq 1 ] && log "WARNING own unit $US is no longer active while waiting"; }
  [ $((i % 36)) -eq 0 ] && log "still waiting for MT2_DONE (poll $i/1080); $US $(systemctl is-active "$US"), $UT $(systemctl is-active "$UT")"
  sleep 100
done
[ $done_seen = 1 ] || log "MT2_DONE not seen within 30 h"
stop_unit "$US" "$PORT"
stop_unit "$UT"
log "queue END"
