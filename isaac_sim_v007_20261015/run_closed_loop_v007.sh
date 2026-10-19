#!/bin/bash
# v007 closed-loop comparison with the official site (local replica, not an official score).
# Two Isaac processes in total (G on GPU0, ACT on GPU1), low priority; started after the G2A main session freed the machine.
cd /root/autodl-tmp/tower_sim/v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
run() {  # tag port policy_id orientation gpu cores
  timeout 7200 taskset -c $6 nice -n 19 $PY closed_loop_v007.py --port $2 --expected-policy-id $3 --episodes validation \
    --seed 0 --image-orientation $4 --gpu $5 --tag $1 > logs/$1.log 2>&1
  echo "$1 exit $? $(date -u)" >> logs/cl_done.txt
}
( run cl_G_official 18788 task32-pi05-G15000events-hold100-v1 official 0 0-11
  run cl_G_dataset 18788 task32-pi05-G15000events-hold100-v1 dataset 0 0-11 ) &
( run cl_ACT_official 18796 task32-act-s43-v1 official 1 12-23
  run cl_ACT_dataset 18796 task32-act-s43-v1 dataset 1 12-23 ) &
wait
echo ALL_DONE >> logs/cl_done.txt
