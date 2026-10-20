#!/bin/bash
# queue_aliyun_molmo.sh -- v007 round for the FINAL MolmoAct2-E1 checkpoint, Aliyun side (2026-10-20). Eval-only
# endpoint on 127.0.0.1, never routed through the gateway or the public tunnel. Local replica evaluation; NOT an
# official score. Prepared by the molmo_eval task (modelled on evaluation/precision_20261019/e5/v007_e6aux/
# queue_aliyun_e6aux.sh); launched only by the main session:
#   systemd-run --unit=tower-eval-molmo-queue --collect \
#     -p Environment=GPU=4 -p Environment=DTYPE=fp32-amp -p Environment=CKSTEP=006000 \
#     /bin/bash /nvme4/tower-challenge-training/molmoact2_20261020/eval/v007/queue_aliyun_molmo.sh
# Settings (environment; defaults in brackets):
#   GPU [4]          serving GPU, 4 (after tower-molmo-e1 ends) or 7 (headroom; refused while gpu7.lock is held)
#   DTYPE [fp32-amp] serve dtype chosen by the parity gate (eval/parity/PARITY_REPORT.md)
#   CKSTEP [006000]  checkpoint of run molmo_e1_lora_b16_s42_20261020
#   GPU_FALLBACK []  optional second GPU (4 or 7) tried only after the primary GPU has been refused for >= 1 h
#                    (e.g. GPU=4 GPU_FALLBACK=7: GPU7 headroom is free of eval servers once the E6/AUX queue ends)
# Order (every wait is bounded):
#   1. Training finished (<= 10 h): unit tower-molmo-e1 not active; checkpoints/$CKSTEP/pretrained_model/
#      model.safetensors present; training_state/training_step.json step == CKSTEP; steps.jsonl has 'train_done'.
#   2. AutoDL molmo_v007/state/PREDECESSORS_DONE (<= 48 h). The AutoDL queue writes it once every predecessor
#      marker exists (E6/AUX CHAIN2_DONE, and the MT2 chain's final marker if that chain is queued first), so GPU4
#      stays free until Isaac can actually start.
#   3. GPU ready (<= 6 h): run_serve_molmo_eval.sh with MOLMO_DRY_RUN=1 passes (GPU4 idle / enough free memory,
#      lock free, port free).
#   4. Reverse tunnel unit tower-eval-molmo-tunnel (Restart=on-failure) via the unchanged
#      evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh: AutoDL 127.0.0.1:18818 -> 9391 (18816 belongs to the F1 eval tunnel).
#      (no second forward).
#   5. Server unit tower-eval-molmo-mean8: run_serve_molmo_eval.sh on 127.0.0.1:9391, mean8, done-hold 100; waits
#      for READY_LOCALHOST (<= 30 min) and records the identity line.
#   6. AutoDL molmo_v007/state/CHAIN_DONE (<= 40 h), then stops ITS OWN server and tunnel units.
# Touches only the units it creates (tower-eval-molmo-{tunnel,mean8}); the training unit is only queried. e2hc, the
# E6/AUX units, every other unit/service, the gateway, the public tunnel and routes are never touched.
# Log: eval/v007/logs/queue.log; launcher output eval/v007/logs/launch_<KEY>.out; server log eval/v007/serve/<KEY>.log.
set -u
B=/nvme4/tower-challenge-training
W=$B/molmoact2_20261020
D=$W/eval/v007
RUN=molmo_e1_lora_b16_s42_20261020
STEPS=$W/logs/$RUN.steps.jsonl
TUN=$B/evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh
AQ=/root/autodl-tmp/tower_sim/precision_20261019/molmo_v007/state
GPU=${GPU:-4}; DTYPE=${DTYPE:-fp32-amp}; CKSTEP=${CKSTEP:-006000}; GPU_FALLBACK=${GPU_FALLBACK:-}
CK=$W/runs/$RUN/checkpoints/$CKSTEP
DT=$(printf '%s' "$DTYPE" | tr -d '-')
MODE=mean8; HOLD=100; P1=9391; P2=9392
KEY=v007-molmo-e1-$CKSTEP-$MODE-$DT
ID=eval-molmo-E1-$CKSTEP-$DT-hold$HOLD-camfix-$MODE
UT=tower-eval-molmo-tunnel; US=tower-eval-molmo-mean8; UTRAIN=tower-molmo-e1
LOG=$D/logs/queue.log
mkdir -p "$D/logs" "$D/serve"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case "$GPU" in 4|7) ;; *) log "REFUSED GPU=$GPU (4 or 7)"; exit 2;; esac
case "$GPU_FALLBACK" in ''|4|7) ;; *) log "REFUSED GPU_FALLBACK=$GPU_FALLBACK (empty, 4 or 7)"; exit 2;; esac
case "$DTYPE" in fp32-amp|bf16|fp32) ;; *) log "REFUSED DTYPE=$DTYPE"; exit 2;; esac
case "$CKSTEP" in [0-9][0-9][0-9][0-9][0-9][0-9]) ;; *) log "REFUSED CKSTEP=$CKSTEP"; exit 2;; esac
exec 8>>"$D/queue.lock"
flock -n 8 || { log "REFUSED: another queue instance holds $D/queue.lock"; exit 3; }
autodl(){ ssh -p 17157 -i /root/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 \
          -o ServerAliveCountMax=2 root@connect.westd.seetacloud.com "$@" 2>/dev/null < /dev/null; }

train_done(){ # 0 when the run has ended with checkpoint CKSTEP complete
  systemctl is-active --quiet "$UTRAIN" && return 1
  [ -f "$CK/pretrained_model/model.safetensors" ] && [ -f "$CK/pretrained_model/config.json" ] || return 1
  [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$CK/training_state/training_step.json" 2>/dev/null)" = "$((10#$CKSTEP))" ] || return 1
  grep -q '"event": "train_done"' "$STEPS" 2>/dev/null || return 1
  return 0
}
start_server(){
  local i
  if systemctl is-active --quiet "$US"; then log "$US already active; not starting another"; return 3; fi
  systemd-run --unit="$US" --collect --description="MolmoAct2-E1 v007 eval-only serve_molmo $MODE $DTYPE ($RUN $CKSTEP hold$HOLD camfix) 127.0.0.1:$P1" \
    /bin/sh -c "exec /bin/sh $D/run_serve_molmo_eval.sh $GPU $KEY $CK $ID $P1 $MODE $DTYPE $HOLD >> $D/logs/launch_$KEY.out 2>&1" \
    >> "$LOG" 2>&1 || { log "systemd-run $US failed"; return 3; }
  log "$US started ($KEY, GPU$GPU, port $P1, $MODE, $DTYPE)"
  for i in $(seq 1 120); do                                  # <= 30 min (load ~40 s, identity hashing of ~45 GB, warm-up)
    if grep -q "^READY_LOCALHOST $P1 $ID $MODE $DTYPE " "$D/serve/$KEY.log" 2>/dev/null; then
      log "$KEY READY (main pid $(systemctl show -p MainPID --value "$US")): $(grep "^READY_LOCALHOST $P1 " "$D/serve/$KEY.log" | tail -n 1)"
      log "$KEY $(grep '^IDENTITY ' "$D/serve/$KEY.log" | tail -n 1 | cut -c1-120)"
      return 0
    fi
    if ! systemctl is-active --quiet "$US"; then
      log "$US exited before READY; last lines:"; tail -n 5 "$D/logs/launch_$KEY.out" "$D/serve/$KEY.log" >> "$LOG" 2>&1; return 4
    fi
    sleep 15
  done
  log "$KEY not READY after 30 min; stopping own unit $US"; stop_unit "$US" "$P1"; return 5
}
stop_unit(){ # unit [port]
  local i
  if systemctl is-active --quiet "$1"; then systemctl stop "$1" >> "$LOG" 2>&1; log "stopped own unit $1"; else log "own unit $1 not active"; fi
  if [ -n "${2:-}" ]; then
    for i in $(seq 1 24); do ss -ltn | grep -q "[:.]$2 " || break; sleep 5; done
  fi
}
wait_marker(){ # name max_polls(100 s apart) [unit_to_watch] -> 0 when AutoDL state/<name> exists
  local i noted=0
  for i in $(seq 1 "$2"); do
    if autodl "test -e $AQ/$1"; then log "AutoDL $1: $(autodl "cat $AQ/$1" | head -c 300)"; return 0; fi
    if [ -n "${3:-}" ] && [ $noted -eq 0 ] && ! systemctl is-active --quiet "$3"; then log "WARNING own unit $3 is no longer active while waiting for $1"; noted=1; fi
    [ $((i % 36)) -eq 0 ] && log "still waiting for $1 (poll $i/$2)${3:+; $3 $(systemctl is-active "$3")}"
    sleep 100
  done
  return 1
}

log "queue START pid=$$ GPU=$GPU DTYPE=$DTYPE CK=$CK KEY=$KEY ID=$ID"
ok=0
for i in $(seq 1 360); do                                     # <= 10 h
  if train_done; then ok=1; break; fi
  [ $((i % 18)) -eq 1 ] && log "waiting for the end of training ($UTRAIN $(systemctl is-active "$UTRAIN"); checkpoint $CKSTEP $([ -d "$CK" ] && echo present || echo absent)) poll $i/360"
  sleep 100
done
[ $ok -eq 1 ] || { log "training not finished within 10 h; nothing started"; exit 1; }
log "training finished: $CK ($(du -sh "$CK/pretrained_model" | cut -f1)); unit $UTRAIN $(systemctl is-active "$UTRAIN")"
if ! wait_marker PREDECESSORS_DONE 1728; then                # <= 48 h
  log "PREDECESSORS_DONE not seen within 48 h; nothing started"; exit 1
fi
ok=0
for i in $(seq 1 72); do                                      # <= 6 h
  if out=$(MOLMO_DRY_RUN=1 sh "$D/run_serve_molmo_eval.sh" "$GPU" "$KEY" "$CK" "$ID" "$P1" "$MODE" "$DTYPE" "$HOLD" 2>&1); then
    log "server pre-check GPU$GPU: $(printf '%s' "$out" | tail -n 1 | cut -c1-200)"; ok=1; break
  fi
  [ $((i % 6)) -eq 1 ] && log "server pre-check GPU$GPU refused ($i/72): $(printf '%s' "$out" | tail -n 1 | cut -c1-200)"
  if [ -n "$GPU_FALLBACK" ] && [ "$i" -ge 12 ] && [ "$GPU_FALLBACK" != "$GPU" ]; then   # after >= 1 h on the primary GPU
    if out=$(MOLMO_DRY_RUN=1 sh "$D/run_serve_molmo_eval.sh" "$GPU_FALLBACK" "$KEY" "$CK" "$ID" "$P1" "$MODE" "$DTYPE" "$HOLD" 2>&1); then
      log "GPU$GPU still refused after $i polls; using GPU_FALLBACK=$GPU_FALLBACK: $(printf '%s' "$out" | tail -n 1 | cut -c1-200)"
      GPU=$GPU_FALLBACK; ok=1; break
    fi
  fi
  sleep 300
done
[ $ok -eq 1 ] || { log "GPU$GPU not available within 6 h; nothing started (AutoDL queue will time out on its greeting wait)"; exit 1; }
if systemctl is-active --quiet "$UT"; then
  log "$UT already active"
else
  systemd-run --unit="$UT" --collect -p Restart=on-failure -p RestartSec=30 \
    --description="MolmoAct2-E1 v007 eval-only reverse tunnel AutoDL 18818->$P1" \
    /bin/sh "$TUN" 18818:$P1 >> "$LOG" 2>&1 || log "systemd-run $UT failed"
fi
sleep 10
systemctl is-active --quiet "$UT" && log "$UT active" || log "WARNING $UT not active"
start_server; r=$?
log "server start rc=$r (on failure the AutoDL queue aborts after its greeting timeout and writes CHAIN_DONE)"
if ! wait_marker CHAIN_DONE 1440 "$US"; then                 # <= 40 h
  log "CHAIN_DONE not seen within 40 h"
fi
stop_unit "$US" "$P1"
stop_unit "$UT"
log "queue END"
