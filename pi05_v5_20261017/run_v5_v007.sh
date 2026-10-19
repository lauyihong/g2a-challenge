#!/bin/bash
# E4 / E2b paired v007 closed loop (2026-10-17). Endpoints: Aliyun GPU2/3 eval-only camfix+hold100 servers via
# tower-eval-replica-tunnel-v5 (18805 E1, 18806 E4, 18807 E2b). 7 validation nominal scenes x seed, 210 s, official
# image orientation, videos: the same arguments as run_round2_v007.sh / run_mt_v007.sh (E1 seed 0 = cl_E1_camfix_official,
# same code hashes and arguments, reused). Two Isaac processes at most; one retry on a start-up segfault.
cd /root/autodl-tmp/tower_sim/v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
DONE=logs/v5_done.txt
E1=eval-pi05-E1-cont7500-final-hold100-camfix
E4=eval-pi05-E4-placeloss3-cont7500-final-hold100-camfix
E2B=eval-pi05-E2b-place3only-cont7500-final-hold100-camfix
run() {  # tag port policy_id seed gpu cores
  for attempt in 1 2; do
    timeout 7200 taskset -c $6 nice -n 19 $PY closed_loop_v007.py --port $2 --expected-policy-id $3 --episodes validation \
      --seed $4 --image-orientation official --gpu $5 --tag $1 --video > logs/$1.log 2>&1
    rc=$?
    echo "$1 attempt$attempt exit $rc $(date -u)" >> $DONE
    if [ $rc -eq 139 ] && [ ! -e results/$1/summary.json ]; then
      mv logs/$1.log logs/$1_attempt${attempt}_segfault.log; rm -rf results/$1; sleep 30; continue
    fi
    break
  done
}
( run cl_E4_camfix_official_s0 18806 $E4 0 0 0-11
  run cl_E1_camfix_official_s42 18805 $E1 42 0 0-11
  run cl_E4_camfix_official_s42 18806 $E4 42 0 0-11
  run cl_E4_camfix_official_s43 18806 $E4 43 0 0-11 ) &
( sleep 120
  run cl_E2b_camfix_official_s0 18807 $E2B 0 1 12-23
  run cl_E1_camfix_official_s43 18805 $E1 43 1 12-23
  run cl_E2b_camfix_official_s42 18807 $E2B 42 1 12-23
  run cl_E2b_camfix_official_s43 18807 $E2B 43 1 12-23 ) &
wait
echo ALL_DONE >> $DONE
