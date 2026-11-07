#!/bin/bash
# usage: run_train.sh TAG VARIANT [extra args]   (GPU3 only)
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
TAG=$1; V=$2; shift 2
cd $R; mkdir -p models/$TAG logs
CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 timeout 10800 /nvme4/tower-challenge-training/venv_openpi_torch_20261024/bin/python -B tools/train_t5.py $V data models/$TAG --tag $TAG "$@" > logs/train_${TAG}_${V:0:7}.log 2>&1
echo "TRAIN_END $TAG $V rc=$? $(date -u)" >> logs/train_done.txt
