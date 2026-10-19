#!/bin/bash
# Run two v007 closed-loop groups in parallel (GPU0 / GPU1), official orientation unless given, staggered start.
# usage: [VIDEO=""] run_pair_v007.sh DONEFILE TAG0 PORT0 PID0 [ORIENT0] -- TAG1 PORT1 PID1 [ORIENT1]
# Videos are on by default. A Kit segfault before any result exists is retried once (seen twice at start-up).
cd /root/autodl-tmp/tower_sim/v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
DONE=logs/$1; shift
VIDEO=${VIDEO---video}
run() {  # tag port policy_id orientation gpu cores
  for attempt in 1 2; do
    timeout 7200 taskset -c $6 nice -n 19 $PY closed_loop_v007.py --port $2 --expected-policy-id $3 --episodes validation \
      --seed 0 --image-orientation $4 --gpu $5 --tag $1 $VIDEO > logs/$1.log 2>&1
    rc=$?
    echo "$1 attempt$attempt exit $rc $(date -u)" >> $DONE
    if [ $rc -eq 139 ] && [ ! -e results/$1/summary.json ]; then
      mv logs/$1.log logs/$1_attempt${attempt}_segfault.log
      rm -rf results/$1
      sleep 30
      continue
    fi
    break
  done
}
A=(); B=(); cur=A
for x in "$@"; do if [ "$x" = "--" ]; then cur=B; elif [ $cur = A ]; then A+=("$x"); else B+=("$x"); fi; done
if [ ${#A[@]} -gt 0 ]; then ( run "${A[0]}" "${A[1]}" "${A[2]}" "${A[3]:-official}" 0 0-11 ) & fi
if [ ${#B[@]} -gt 0 ]; then ( sleep 90; run "${B[0]}" "${B[1]}" "${B[2]}" "${B[3]:-official}" 1 12-23 ) & fi
wait
echo ALL_DONE >> $DONE
