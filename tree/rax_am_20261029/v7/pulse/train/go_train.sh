#!/bin/bash
# [v7t4 pulse] Aliyun: starts training rounds in the background. usage: go_train.sh "TAG G42 G43" "TAG G42 G43" ...
cd /nvme4/tower-challenge-training/rax_am_20261029/v7/pulse/train || exit 1
for x in "$@"; do
  set -- $x
  nohup setsid bash run_train.sh $1 $PWD/rules_$1.json $2 $3 > logs_$1.out 2>&1 < /dev/null &
done
sleep 3
date -u
