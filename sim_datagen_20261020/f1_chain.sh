#!/bin/bash
# Aliyun: (A) as soon as 8 pass-2 episodes exist on AutoDL, pull them and run a 3-step F1 scratch smoke on GPU5 (GPU5
# is idle until the full data is ready; this catches trainer/data errors early, it does not delay training);
# (B) after pull_and_prepare.sh reports PREPARED_OK, run g2_check and, if it passes, start F1 training on GPU5.
# Bounded waits; never touches other GPUs or services.
set -u
D=/nvme4/tower-challenge-training/evaluation/datagen_20261020
B=/nvme4/tower-challenge-training
REMOTE=root@connect.westd.seetacloud.com
RD=/root/autodl-tmp/tower_sim/datagen_20261020
SSH="ssh -p 17157 -o ConnectTimeout=20 -o BatchMode=yes"
PYP=$B/.venv/bin/python
NAME=pi05v3_F1_d1v1_s42_cont7500_lr5e6_20261020
DL=2026-10-21T12:00:00+00:00
cd $D
# ---- A: early smoke on a few episodes
for i in $(seq 1 600); do
  n=$($SSH $REMOTE "ls $RD/runs/d1v1_pass2_a/episodes 2>/dev/null | grep -c hdf5" < /dev/null)
  [ "${n:-0}" -ge 8 ] && break
  sleep 60
done
echo "SMOKE_DATA n=${n:-0} $(date -u)"
if [ "${n:-0}" -ge 8 ]; then
  mkdir -p smoke_eps
  files=$($SSH $REMOTE "ls $RD/runs/d1v1_pass2_a/episodes | grep hdf5 | head -8" < /dev/null)
  for f in $files; do rsync -a -e "$SSH" $REMOTE:$RD/runs/d1v1_pass2_a/episodes/$f smoke_eps/; done
  rm -rf smoke_prepared
  nice -n 19 $PYP -I prepare_gen.py --src smoke_eps --out $D/smoke_prepared && \
    sh run_f1.sh smoke 5 $D/smoke_prepared $DL && echo "SMOKE_OK $(date -u)" || echo "SMOKE_FAIL $(date -u)"
fi
# ---- B: full data -> G2 -> train
for i in $(seq 1 960); do grep -q 'PREPARED_OK' pull_and_prepare.log && break; sleep 60; done
grep -q 'PREPARED_OK' pull_and_prepare.log || { echo "NO_PREPARED_DATA $(date -u)"; exit 1; }
$PYP -I g2_check.py --d1 $B/comparison/prepared_d1_v1 | tail -3
grep -q '"ok": true' $B/comparison/prepared_d1_v1/g2_check.json || { echo "G2_FAIL -> not training $(date -u)"; exit 1; }
sh run_f1.sh train 5 $NAME $B/comparison/prepared_d1_v1 $DL
echo "F1_LAUNCHED $(date -u)"
