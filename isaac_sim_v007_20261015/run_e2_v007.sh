#!/bin/bash
# v007 closed loop for E2+hold (eval-only endpoints from the G2A main session; local replica, not an official score).
# At most 2 Isaac processes; staggered start (simultaneous Kit start segfaulted once).
cd /root/autodl-tmp/tower_sim/v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
run() {  # tag port policy_id orientation gpu cores
  timeout 7200 taskset -c $6 nice -n 19 $PY closed_loop_v007.py --port $2 --expected-policy-id $3 --episodes validation \
    --seed 0 --image-orientation $4 --gpu $5 --tag $1 > logs/$1.log 2>&1
  echo "$1 exit $? $(date -u)" >> logs/e2_done.txt
}
( run cl_E2_camfix_official 18798 eval-pi05-E2-place3-cont7500-final-hold100-camfix official 0 0-11
  run cl_E2_asdelivered_dataset 18799 eval-pi05-E2-place3-cont7500-final-hold100-asdelivered dataset 0 0-11 ) &
( sleep 90
  run cl_E2_asdelivered_official 18799 eval-pi05-E2-place3-cont7500-final-hold100-asdelivered official 1 12-23 ) &
wait
echo ALL_DONE >> logs/e2_done.txt
