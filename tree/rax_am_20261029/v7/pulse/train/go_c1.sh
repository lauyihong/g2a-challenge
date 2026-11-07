#!/bin/bash
# [v7t4 pulse] Aliyun: candidate 1 = rax-am-t4-v7p from teacher tag TAG42 (4-2) and TAG43 (4-3). Assembles it, copies it to AutoDL, starts the CPU gate in the background, starts the paired-eval services of 4-2 now; 4-3 services start after the gate ended (the gate's short shim test borrows port 9879).
# usage: go_c1.sh TAG42 TAG43 [NAME]
T=/nvme4/tower-challenge-training
R=$T/rax_am_20261029
H=$R/v7/pulse/train
PY=$T/.venv/bin/python
A=$1; B=$2
N=${3:-rax-am-t4-v7p}
V42=task4-2_full_tower_pushdown_2; V43=task4-3_full_tower_pushdown_3
cd $H || exit 1
mkdir -p models/c_$N data/c_$N
rm -rf models/c_$N/* data/c_$N/*
ln -s $H/models/$A/$V42 models/c_$N/$V42
ln -s $H/models/$B/$V43 models/c_$N/$V43
ln -s $H/data/$A/$V42 data/c_$N/$V42
ln -s $H/data/$B/$V43 data/c_$N/$V43
$PY -B make_bundle_v7p.py models/c_$N data/c_$N bundles/$N $N "v7p teacher 4-2 $A, 4-3 $B" 2>&1 | cut -c1-200
sha256sum bundles/$N.sha256 | cut -c1-64
bash sync_bundle.sh $N
(nohup setsid bash cpu_gate_v7p.sh $N > logs_gate_$N.out 2>&1 < /dev/null &)
cd $R/v7/pulse/pair || exit 1
bash srv_pulse.sh start 4-2 $H/bundles/$N 2>&1 | cut -c1-120
$PY -B get_ids.py | tail -n 1 > arms.json
cat arms.json
date -u
