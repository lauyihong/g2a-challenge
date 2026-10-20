#!/bin/bash
# Guarded launcher for ONE D1 Isaac process (AutoDL).  usage: run_gen.sh LOGFILE TIMEOUT_S [v007_gen.py args...]
# - serialised among D1 jobs by flock on datagen_20261020/datagen.lock (does NOT take precision_20261019/isaac.lock,
#   never touches other processes);
# - physics-only modes are allowed next to running evaluations; '--images 5hz' refuses while >= 2 other GPU compute
#   processes run (rendering contention with evaluations);
# - needs >= 24 GB free on the chosen GPU (least memory used); timeout + nice 19; no bytecode written into v007/.
set -u
D=/root/autodl-tmp/tower_sim/datagen_20261020
LOCK=${DATAGEN_LOCK:-$D/datagen.lock}   # a second parallel D1 process uses DATAGEN_LOCK=$D/datagen2.lock
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
LOG=$1; TMO=$2; shift 2
exec 9>>"$LOCK"
if ! flock -w 600 9; then echo "LOCK_TIMEOUT $(date -u)" >> "$LOG"; exit 75; fi
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | grep -c .)
case " $* " in *" --images 5hz "*) if [ "$n" -ge 2 ]; then echo "REFUSE $(date -u): rendering job while $n GPU processes run" >> "$LOG"; exit 76; fi;; esac
if [ -n "${FORCE_GPU:-}" ]; then GPU=$FORCE_GPU; FREE=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); else
read -r GPU FREE <<<"$(nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | awk -F', *' '{print $1, $3}')"; fi
if [ "$FREE" -lt 24000 ]; then echo "REFUSE $(date -u): gpu $GPU free ${FREE} MiB" >> "$LOG"; exit 77; fi
echo "START $(date -u) gpu=$GPU free=${FREE}MiB gpu_procs_before=$n timeout=$TMO args=$*" >> "$LOG"
cd "$D" || exit 1
PYTHONDONTWRITEBYTECODE=1 timeout "$TMO" nice -n 19 "$PY" "$D/v007_gen.py" "$@" --gpu "$GPU" >> "$LOG" 2>&1
rc=$?
echo "END $(date -u) rc=$rc" >> "$LOG"
exit $rc
