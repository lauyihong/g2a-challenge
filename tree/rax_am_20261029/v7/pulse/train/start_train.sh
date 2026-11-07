#!/bin/bash
# [v7t4 pulse] Aliyun: starts run_train.sh in the background on the two GPUs with the least memory in use among 0,1,2,3,5,6,7 that run nothing. usage: start_train.sh TAG RULES_FILE_NAME
H=/nvme4/tower-challenge-training/rax_am_20261029/v7/pulse/train
cd $H || exit 1
TAG=$1; RULES=$H/$2
G=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '$1!=4 && $2<5 && $3<500 {print $1}' | tail -n 2 | tr '\n' ' ')
set -- $G
[ $# -eq 2 ] || { echo "NO_GPU: $G"; exit 2; }
echo "gpus $1 $2"
nohup setsid bash run_train.sh $TAG $RULES $1 $2 > logs_$TAG.out 2>&1 < /dev/null &
