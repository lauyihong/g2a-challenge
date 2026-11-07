#!/bin/bash
# [v7t4 pulse] Aliyun: assembles the bundle of each finished training tag and copies it to AutoDL. usage: build_all.sh TAG [TAG...]
cd /nvme4/tower-challenge-training/rax_am_20261029/v7/pulse/train || exit 1
for t in "$@"; do
  grep -q TRAIN_DONE logs/$t.log || { echo "$t not done"; continue; }
  grep -q "PERCEPT DIFF" logs/$t.log && { echo "$t PERCEPT DIFF"; continue; }
  /nvme4/tower-challenge-training/.venv/bin/python -B make_bundle_v7p.py models/$t data/$t bundles/rax-am-t4-v7p-$t rax-am-t4-v7p-$t "v7p teacher $t" 2>&1 | head -1 | cut -c1-140
  bash sync_bundle.sh rax-am-t4-v7p-$t
done
