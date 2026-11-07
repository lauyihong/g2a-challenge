#!/bin/bash
# RAX-AM t5: one Isaac job on AutoDL under state/rax_am_slot.lock (coordinator 10-29: one lock for all three RAX-AM families; one job per lock
# hold, released when the job ends). Inside the lock the job starts only while the whole machine runs < 2 Isaac (coordinator 10-29: RAX-AM T1-5 together at most 1 Isaac)
# processes (isaac_count.py; re-checked every 60 s, at most 240 times = 4 h, then gives up). T4 dev has priority.
# usage: run_job_adl.sh TAG TIMEOUT_S script.py args...   (log: logs/TAG.log; last line 'END rc=..')
cd /root/autodl-tmp/tower_sim/rax_am_20261029/t5
export TERM=xterm OMNI_KIT_ACCEPT_EULA=YES
TAG=$1; TO=$2; shift 2
mkdir -p logs
echo "QUEUED $(date -u)" > logs/$TAG.log
flock /root/autodl-tmp/tower_sim/state/rax_am_slot.lock bash -c '
  n=0
  until [ "$(python3 /root/autodl-tmp/tower_sim/full_replica_20261025/isaac_count.py)" -lt 2 ]; do
    n=$((n + 1)); [ $n -gt 240 ] && { echo "GAVE_UP waiting for an Isaac slot $(date -u)"; exit 7; }; sleep 60; done
  echo "START $(date -u) isaac_count=$(python3 /root/autodl-tmp/tower_sim/full_replica_20261025/isaac_count.py)"
  cd /root/autodl-tmp/tower_sim/rax_t5_20261026
  timeout "$0" taskset -c 0-23 nice -n 10 /root/autodl-tmp/envs/isaaclab51/bin/python "$@"' "$TO" "$@" >> logs/$TAG.log 2>&1
echo "END rc=$? $(date -u)" >> logs/$TAG.log
# coordinator 10-29: after releasing the lock wait >= 10 min before applying again (jobs <= 60 min)
echo "COOLDOWN 600 s $(date -u)" >> logs/$TAG.log
sleep 600
