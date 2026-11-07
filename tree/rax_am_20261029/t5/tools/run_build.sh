#!/bin/bash
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
mkdir -p $R/data $R/logs
cd $R
for V in task5-2_tower_insertion_2 task5-3_tower_insertion_3; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 timeout 7200 /nvme4/tower-challenge-training/.venv/bin/python -B tools/build_data_t5.py $V data --procs 48 > logs/build_${V:0:7}.log 2>&1
done
echo BUILD_ALL_DONE >> logs/build_done.txt
