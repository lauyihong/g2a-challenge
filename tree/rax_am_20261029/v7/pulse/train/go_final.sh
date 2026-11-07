#!/bin/bash
# [v7t4 pulse] Aliyun: assembles the candidate rax-am-t4-v7p from a finished training tag, copies it to AutoDL, runs the CPU gate (uses port 9879 for its own short test), then starts the paired-eval services (ports 9870-9879, localhost, nice 10) and prints arms.json.
# usage: go_final.sh TAG
T=/nvme4/tower-challenge-training
R=$T/rax_am_20261029
H=$R/v7/pulse/train
PY=$T/.venv/bin/python
TAG=$1
N=rax-am-t4-v7p
cd $H || exit 1
$PY -B make_bundle_v7p.py models/$TAG data/$TAG bundles/$N $N "v7p teacher $TAG" 2>&1 | cut -c1-200
bash sync_bundle.sh $N
bash cpu_gate_v7p.sh $N > logs_gate_final.out 2>&1
cut -c1-120 gate_$N/run.log
tail -n 1 gate_$N/static.log | cut -c1-120
cd $R/v7/pulse/pair || exit 1
bash srv_pulse.sh start 4-2 $H/bundles/$N 2>&1 | cut -c1-120
bash srv_pulse.sh start 4-3 $H/bundles/$N 2>&1 | cut -c1-120
$PY -B get_ids.py > arms.json
cat arms.json
sha256sum $H/bundles/$N.sha256
date -u
