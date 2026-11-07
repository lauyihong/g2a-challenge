#!/bin/bash
# Offline metrics (validation demos) for several bundles, CPU, in parallel. usage: offline_all.sh BUNDLE_NAME...
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
cd $R
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for N in "$@"; do
  mkdir -p out/$N
  for V in task5-2_tower_insertion_2 task5-3_tower_insertion_3; do
    [ $V = task5-2_tower_insertion_2 ] && S=16 || S=32
    nice /nvme4/tower-challenge-training/.venv/bin/python -B tools/offline_eval_t5.py $V data bundles/$N out/$N/offline_${V:0:7}.json --stride $S > out/$N/offline_${V:0:7}.log 2>&1 &
  done
done
wait
echo "OFFLINE_DONE $* $(date -u)" >> logs/offline_done.txt
