#!/bin/bash
# F1 v007 evaluation, Aliyun side (local replica; NOT an official score).  E5 mode (mean8), same serve_v6.py as E1/E6.
# 1. waits (bounded 8 h) for the F1 run to finish (PI05_V2_COMPLETE) and GPU5 to be free (user gave GPU5 to F1);
# 2. own units: tower-eval-f1-tunnel (AutoDL 127.0.0.1:18816 -> 9286, unchanged run_replica_tunnel_eval.sh) and
#    tower-eval-f1-mean8 (serve_v6.py on GPU5, MEM .30, localhost only, never routed through the gateway);
# 3. waits (bounded 30 h) for AutoDL datagen_20261020/f1_eval/state/DONE, then stops its own two units.
set -u
B=/nvme4/tower-challenge-training
D=$B/evaluation/datagen_20261020
E5=$B/evaluation/precision_20261019/e5
RUN=pi05v3_F1_d1v1_s42_cont7500_lr5e6_20261020
KEY=v007-f1-mean8; PORT=9286; RPORT=18816; ID=eval-pi05-F1-d1v1-final-hold100-camfix-mean8
UT=tower-eval-f1-tunnel; US=tower-eval-f1-mean8
LOG=$D/logs/f1_eval_aliyun.log
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
autodl(){ ssh -p 17157 -i /root/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 root@connect.westd.seetacloud.com "$@" 2>/dev/null < /dev/null; }
log "START"
for i in $(seq 1 96); do grep -q "PI05_V2_COMPLETE $RUN" $D/logs/$RUN.log 2>/dev/null && break; sleep 300; done
grep -q "PI05_V2_COMPLETE $RUN" $D/logs/$RUN.log || { log "F1 not complete; giving up"; exit 1; }
[ -d $B/comparison/runs/$RUN/checkpoints ] || { log "no checkpoints"; exit 1; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 5)
for i in $(seq 1 60); do nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID" || break; sleep 30; done
log "F1 complete; checkpoints: $(ls $B/comparison/runs/$RUN/checkpoints | tr '\n' ' ')"
systemd-run --unit=$UT --collect -p Restart=on-failure -p RestartSec=15s --description="F1 v007 eval-only reverse tunnel AutoDL $RPORT->$PORT" \
  /bin/sh $B/evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh $RPORT:$PORT >> "$LOG" 2>&1 || { log "tunnel start failed"; exit 1; }
mkdir -p $E5/serve $E5/tmp
systemd-run --unit=$US --collect --description="F1 v007 eval-only serve_v6 mean8 127.0.0.1:$PORT (GPU5)" /bin/sh -c "cd $B && \
  export CUDA_VISIBLE_DEVICES=5 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=.30 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$E5/tmp && \
  umask 077 && echo LAUNCH \$(date -u +%FT%TZ) GPU=5 mode=mean8 port=$PORT >> $E5/serve/$KEY.log && \
  exec $B/comparison/vendor/openpi/.venv/bin/python -u $E5/serve_v6.py --key $KEY --run $RUN --checkpoint final --policy-id $ID \
  --port $PORT --done-hold 100 --inference-mode mean8 >> $E5/serve/$KEY.log 2>&1" >> "$LOG" 2>&1 || { log "serve start failed"; exit 1; }
for i in $(seq 1 80); do grep -q "^READY_LOCALHOST $PORT $ID mean8 " $E5/serve/$KEY.log 2>/dev/null && break; sleep 15; done
grep -q "^READY_LOCALHOST $PORT $ID mean8 " $E5/serve/$KEY.log || { log "serve not READY; stopping"; systemctl stop $US $UT; exit 1; }
log "READY: $(grep "^READY_LOCALHOST $PORT " $E5/serve/$KEY.log | tail -1)"
autodl "mkdir -p /root/autodl-tmp/tower_sim/datagen_20261020/f1_eval/state && touch /root/autodl-tmp/tower_sim/datagen_20261020/f1_eval/state/SERVER_READY"
for i in $(seq 1 1080); do autodl "test -e /root/autodl-tmp/tower_sim/datagen_20261020/f1_eval/state/DONE" && break; sleep 100; done
log "AutoDL DONE marker: $(autodl "cat /root/autodl-tmp/tower_sim/datagen_20261020/f1_eval/state/DONE")"
systemctl stop $US $UT >> "$LOG" 2>&1; log "stopped own units $US $UT"
