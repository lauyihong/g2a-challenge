#!/bin/bash
# RAX-AM t5 CPU checks on Aliyun for one bundle: offline metrics (validation demos) + end-to-end program tests
# (replay and kinematic modes) on one validation demo per variant. CPU only.
# usage: cpu_tests.sh BUNDLE_NAME [EP52] [EP53]     outputs: out/<BUNDLE_NAME>/
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
PY=/nvme4/tower-challenge-training/.venv/bin/python
NAME=$1
EP52=${2:-episode_000067_20260914T140503Z_eabc3973}
EP53=${3:-episode_000014_20260914T152644Z_7f5ca17b}
B=$R/bundles/$NAME
O=$R/out/$NAME
mkdir -p $O
cd $R
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for V in task5-2_tower_insertion_2 task5-3_tower_insertion_3; do
  [ $V = task5-2_tower_insertion_2 ] && EP=$EP52 || EP=$EP53
  [ "${SKIP_OFFLINE:-0}" = 1 ] || nice $PY -B tools/offline_eval_t5.py $V data $B $O/offline_${V:0:7}.json > $O/offline_${V:0:7}.log 2>&1 &
  for M in replay kin; do
    nice timeout 3600 $PY -B tests/test_cpu_t5.py $B $V $EP $M --out $O/cpu_${M}_${V:0:7}.json > $O/cpu_${M}_${V:0:7}.log 2>&1 &
  done
done
wait
grep -h "TEST_PASS\|Error\|assert" $O/*.log
echo "CPU_TESTS_DONE $NAME $(date -u)"
