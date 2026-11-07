#!/bin/bash
# [v7t4 pulse] Aliyun. One training round of the edited teacher: builds the data of both variants, checks percept.json against v2, trains executor + selector per variant on the given GPUs. Log logs/TAG.log, last line TRAIN_DONE. CPU work nice 10.
# usage: run_train.sh TAG RULES_JSON GPU42 GPU43
T=/nvme4/tower-challenge-training
R=$T/rax_am_20261029
H=$R/v7/pulse/train
PY=$T/.venv/bin/python
TAG=$1; RULES=$2; G42=$3; G43=$4
V42=task4-2_full_tower_pushdown_2; V43=task4-3_full_tower_pushdown_3
V2=$R/v4/bundles/rax-am-t4-v2
cd $H/code || exit 1
mkdir -p $H/logs $H/data/$TAG $H/models/$TAG
L=$H/logs/$TAG.log
: > $L
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "BUILD $(date -u +%FT%TZ)" >> $L
nice -n 10 $PY -B build_data.py $H/data/$TAG --rules $RULES --workers 24 --variants $V42 >> $H/logs/$TAG.b42.log 2>&1 &
nice -n 10 $PY -B build_data.py $H/data/$TAG --rules $RULES --workers 24 --variants $V43 >> $H/logs/$TAG.b43.log 2>&1 &
wait
for V in $V42 $V43; do
  cmp $H/data/$TAG/$V/percept.json $V2/models/$V/percept.json && echo "percept same $V" >> $L || echo "PERCEPT DIFF $V" >> $L
done
echo "TRAIN $(date -u +%FT%TZ)" >> $L
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=$G42 nice -n 10 $PY -B train_t4am.py $H/data/$TAG/$V42 $H/models/$TAG/$V42 > $H/logs/$TAG.t42.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G43 nice -n 10 $PY -B train_t4am.py $H/data/$TAG/$V43 $H/models/$TAG/$V43 > $H/logs/$TAG.t43.log 2>&1 &
wait
echo "TRAIN_DONE $(date -u +%FT%TZ)" >> $L
