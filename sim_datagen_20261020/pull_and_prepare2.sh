#!/bin/bash
# Aliyun side (user approved 2026-10-20 "1、2 批准"): wait for AutoDL pass 2, pull the generated episodes into this new
# directory, then build comparison/prepared_d1_v1 with the openpi venv (same PIL/h5py/numpy as the demo prepare).
# Bounded wait (6 h; relaunch of the 14 h waiter that expired at 16:57 UTC). CPU only, nice 19.
set -u
D=/nvme4/tower-challenge-training/evaluation/datagen_20261020
REMOTE=root@connect.westd.seetacloud.com
RD=/root/autodl-tmp/tower_sim/datagen_20261020
SSH="ssh -p 17157 -o ConnectTimeout=20 -o BatchMode=yes"
cd $D
for i in $(seq 1 360); do
  $SSH $REMOTE "test -f $RD/runs/PASS2_DONE" < /dev/null && break
  sleep 60
done
$SSH $REMOTE "test -f $RD/runs/PASS2_DONE" < /dev/null || { echo "PASS2_NOT_DONE $(date -u)"; exit 1; }
mkdir -p d1v1_episodes
for part in a b; do
  timeout 7200 rsync -a -e "$SSH" $REMOTE:$RD/runs/d1v1_pass2_$part/episodes/ d1v1_episodes/ || { echo "RSYNC_FAIL $part"; exit 1; }
  timeout 600 rsync -a -e "$SSH" $REMOTE:$RD/runs/d1v1_pass2_$part/run.json d1v1_episodes/run_pass2_$part.json
done
timeout 600 rsync -a -e "$SSH" $REMOTE:$RD/runs/d1v1_pass1/run.json d1v1_episodes/run_pass1.json
echo "PULLED $(ls d1v1_episodes/*.hdf5 | wc -l) episodes $(du -sh d1v1_episodes | cut -f1) $(date -u)"
nice -n 19 timeout 14400 /nvme4/tower-challenge-training/.venv/bin/python -I prepare_gen.py --src d1v1_episodes \
  --out /nvme4/tower-challenge-training/comparison/prepared_d1_v1 && echo "PREPARED_OK $(date -u)"
