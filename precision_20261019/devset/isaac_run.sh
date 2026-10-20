#!/bin/bash
# Guarded launcher for ONE Isaac Sim process of the dev-set component (AutoDL replica box).
#   usage: isaac_run.sh LOGFILE TIMEOUT_S script.py [args...]      (--gpu N is appended)
# - serialised across precision components by flock on precision_20261019/isaac.lock;
# - refuses if the machine already runs >= 2 GPU compute processes (Isaac limit incl. a peer session);
# - picks the GPU with the least memory in use; timeout + nice 19; no bytecode written into v007/.
set -u
D=/root/autodl-tmp/tower_sim/precision_20261019/devset
LOCK=/root/autodl-tmp/tower_sim/precision_20261019/isaac.lock
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
LOG=$1; TMO=$2; shift 2
exec 9>>"$LOCK"
if ! flock -w 7200 9; then echo "LOCK_TIMEOUT $(date -u)" >> "$LOG"; exit 75; fi
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | grep -c .)
if [ "$n" -ge 2 ]; then echo "REFUSE $(date -u): $n GPU compute processes already running" >> "$LOG"; exit 76; fi
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "START $(date -u) gpu=$GPU gpu_procs_before=$n timeout=$TMO cmd=$*" >> "$LOG"
cd "$D" || exit 1
PYTHONDONTWRITEBYTECODE=1 timeout "$TMO" nice -n 19 "$PY" "$@" --gpu "$GPU" >> "$LOG" 2>&1
rc=$?
echo "END $(date -u) rc=$rc" >> "$LOG"
exit $rc
