#!/bin/bash
# [v7t4 pulse] Aliyun: stops the wrapper of my training rounds before they start training on GPUs that another user now holds; build_data children (CPU) finish and leave the data. Only matches my own script names and my own data paths.
for t in p q r s t; do
  pkill -f "bash run_train.sh $t /nvme4/tower-challenge-training/rax_am_20261029/v7/pulse/train/rules_$t.json"
done
sleep 1
pkill -f "train_t4am.py /nvme4/tower-challenge-training/rax_am_20261029/v7/pulse/train/data/"
sleep 1
ps -eo pid,nice,etimes,args | grep -E "[r]un_train.sh|[t]rain_t4am.py /nvme4/tower-challenge-training/rax_am_20261029/v7" | cut -c1-140
ps -eo args | grep -c "[b]uild_data.py /nvme4/tower-challenge-training/rax_am_20261029/v7/pulse"
date -u
