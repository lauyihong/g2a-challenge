#!/bin/bash
# F1 v007 evaluation, AutoDL side (local replica; NOT an official score).  ONE Isaac process at a time (the E6/AUX
# queue yields to foreign Isaac processes by design); jobs in order: nominal seed 42, nominal seed 43, pose dev set
# seed 42 -- the same tags/settings as E1's E5 round (cl_E1_mean8_official_s42/_s43, dev_E1_mean8_s42) for pairing.
# Seed 0 is not run (never used for selection).  Bounded waits; touches only its own jobs.
set -u
TS=/root/autodl-tmp/tower_sim
Q=$TS/datagen_20261020/f1_eval
V=$TS/v007
DEV=$TS/precision_20261019/devset
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
PORT=18816; ID=eval-pi05-F1-d1v1-final-hold100-camfix-mean8
mkdir -p $Q/state $Q/logs
log(){ echo "$(date -u +%FT%TZ) $*" >> $Q/logs/queue.log; }
for i in $(seq 1 600); do [ -e $Q/state/SERVER_READY ] && break; sleep 60; done   # no ss on AutoDL; the Aliyun side starts the tunnel before writing SERVER_READY
[ -e $Q/state/SERVER_READY ] || { log "server never ready"; exit 1; }
pick_gpu(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k2 -n | head -1 | cut -d, -f1; }
for job in N:cl_F1_mean8_official_s42:42 N:cl_F1_mean8_official_s43:43 D:dev_F1_mean8_s42:42; do
  IFS=: read -r kind tag seed <<<"$job"
  g=$(pick_gpu)
  log "$tag START gpu=$g"
  if [ "$kind" = N ]; then
    ( cd $V && PYTHONDONTWRITEBYTECODE=1 exec timeout 9000 nice -n 19 $PY closed_loop_v007.py --port $PORT --expected-policy-id $ID \
        --episodes validation --seed $seed --image-orientation official --gpu $g --tag $tag --video ) > $Q/logs/$tag.log 2>&1 < /dev/null
  else
    ( cd $DEV && PYTHONDONTWRITEBYTECODE=1 exec timeout 18000 nice -n 19 $PY run_dev_v007_v2.py --tag $tag --scenes all --port $PORT \
        --expected-policy-id $ID --seed $seed --video --gpu $g ) > $Q/logs/$tag.log 2>&1 < /dev/null
  fi
  log "$tag END rc=$?"
done
date -u +%FT%TZ > $Q/state/DONE
log "ALL DONE"
