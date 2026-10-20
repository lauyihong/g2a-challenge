#!/bin/bash
# Guarded launcher for ONE Isaac Sim process of the E6 paired replay precheck (AutoDL replica box).
#   usage: run_replay.sh TAG [extra replay_pair_v6.py args]        (log: e6_replay/logs/TAG.log)
# - serialised with the other precision components by flock on precision_20261019/isaac.lock (wait <= 2 h);
# - refuses if the machine already has >= 2 GPU compute processes or >= 2 Isaac python processes (limit incl. peer);
# - least-used GPU; timeout 1 h; nice 19; PYTHONDONTWRITEBYTECODE=1 (no bytecode written into v007/).
set -u
D=/root/autodl-tmp/tower_sim/precision_20261019/e6_replay
LOCK=/root/autodl-tmp/tower_sim/precision_20261019/isaac.lock
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
TAG=$1; shift
LOG=$D/logs/$TAG.log
exec 9>>"$LOCK"
if ! flock -w 7200 9; then echo "LOCK_TIMEOUT $(date -u)" >> "$LOG"; exit 75; fi
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | grep -c .)
k=$(ps -eo args | grep -c "[i]saacsim51/bin/python")
if [ "$n" -ge 2 ] || [ "$k" -ge 2 ]; then echo "REFUSE $(date -u): gpu_procs=$n isaac_procs=$k" >> "$LOG"; exit 76; fi
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "START $(date -u) gpu=$GPU gpu_procs_before=$n isaac_procs_before=$k tag=$TAG args=$*" >> "$LOG"
cd "$D" || exit 1
PYTHONDONTWRITEBYTECODE=1 timeout 3600 nice -n 19 "$PY" -u replay_pair_v6.py --tag "$TAG" --gpu "$GPU" --no-render "$@" >> "$LOG" 2>&1
rc=$?
echo "END $(date -u) rc=$rc" >> "$LOG"
exit $rc
