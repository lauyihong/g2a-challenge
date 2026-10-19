#!/bin/bash
# Round 2 queue (G2A eval-only endpoints, official orientation, videos). GPU0: E3 then A15000 as-delivered;
# GPU1: after E1 (logs/e1_done.txt ALL_DONE) then A15000 camfix. Two Isaac processes at most.
cd /root/autodl-tmp/tower_sim/v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
DONE=logs/round2_done.txt
run() {  # tag port policy_id gpu cores; one retry on a start-up segfault
  for attempt in 1 2; do
    timeout 7200 taskset -c $5 nice -n 19 $PY closed_loop_v007.py --port $2 --expected-policy-id $3 --episodes validation \
      --seed 0 --image-orientation official --gpu $4 --tag $1 --video > logs/$1.log 2>&1
    rc=$?
    echo "$1 attempt$attempt exit $rc $(date -u)" >> $DONE
    if [ $rc -eq 139 ] && [ ! -e results/$1/summary.json ]; then
      mv logs/$1.log logs/$1_attempt${attempt}_segfault.log; rm -rf results/$1; sleep 30; continue
    fi
    break
  done
}
( run cl_E3_camfix_official 18801 eval-pi05-E3-sf-cont7500-final-hold100-camfix 0 0-11
  run cl_A15000_asdelivered_official 18803 eval-pi05-A15000-final 0 0-11 ) &
( until grep -q ALL_DONE logs/e1_done.txt 2>/dev/null; do sleep 30; done; sleep 30
  run cl_A15000_camfix_official 18802 eval-pi05-A15000-final 1 12-23 ) &
wait
echo ALL_DONE >> $DONE
