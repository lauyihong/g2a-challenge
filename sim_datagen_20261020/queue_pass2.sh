#!/bin/bash
# D1 v1 pass 2 (user approved 2026-10-20 "1、2 批准"): after pass 1 ends and the E5 evaluations have left the GPUs,
# render the kept episodes (rebuilt profile, 3 policy cameras, every 4th 10 Hz step = 2.5 Hz) in two processes, one per
# GPU, split on a batch boundary (160 = 40 batches of 4) so that every batch is identical to pass 1.  Bounded waits.
set -u
D=/root/autodl-tmp/tower_sim/datagen_20261020
cd $D
for i in $(seq 1 360); do grep -q '^END' logs/d1v1_pass1.log && break; sleep 60; done
grep -q '^END .*rc=0' logs/d1v1_pass1.log || { echo "PASS1_NOT_OK $(date -u)"; exit 1; }
for i in $(seq 1 480); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | grep -c .)
  [ "$n" -eq 0 ] && break
  sleep 60
done
[ "$n" -eq 0 ] || { echo "GPUS_BUSY_GIVING_UP $(date -u) n=$n"; exit 1; }
echo "PASS2_START $(date -u)"
COMMON="--mode replay --scenes scenes_train_rand_v1 --replay-dir runs/d1v1_pass1/records --images 5hz --image-stride 4"
FORCE_GPU=0 ./run_gen.sh logs/d1v1_pass2_a.log 43200 $COMMON --out runs/d1v1_pass2_a --offset 0 --limit 160 &
sleep 90
FORCE_GPU=1 DATAGEN_LOCK=$D/datagen2.lock ./run_gen.sh logs/d1v1_pass2_b.log 43200 $COMMON --out runs/d1v1_pass2_b --offset 160 &
wait
echo "PASS2_DONE $(date -u)"
ls runs/d1v1_pass2_a/episodes runs/d1v1_pass2_b/episodes | grep -c hdf5
touch runs/PASS2_DONE
