#!/bin/bash
# rax-t5-20261026: one Isaac job under this task's own slot lock (AutoDL). Starts only while the machine runs < 3 Isaac processes:
# slot 2 is this task's (user 10-26 00:32Z); the only approved extra is grip-state-cls's 3rd process (user 00:5xZ), so the machine
# never exceeds 3.
# usage: run_job.sh TAG TIMEOUT_S script.py args...      (log: logs/TAG.log; last line 'END rc=..')
cd /root/autodl-tmp/tower_sim/rax_t5_20261026
export TERM=xterm OMNI_KIT_ACCEPT_EULA=YES
TAG=$1; TO=$2; shift 2
mkdir -p logs
flock /root/autodl-tmp/tower_sim/state/rax_t5_slot.lock bash -c '
  until [ "$(python3 /root/autodl-tmp/tower_sim/full_replica_20261025/isaac_count.py)" -lt 3 ]; do sleep 20; done
  timeout "$0" taskset -c 0-23 nice -n 10 /root/autodl-tmp/envs/isaaclab51/bin/python "$@"' "$TO" "$@" > logs/$TAG.log 2>&1
echo "END rc=$? $(date -u)" >> logs/$TAG.log
