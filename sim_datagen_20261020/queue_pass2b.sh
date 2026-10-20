#!/bin/bash
# Replaces the GPU1 half of queue_pass2.sh (10-20 06:1x UTC): PhysX replays are bit-identical only on the GPU that ran
# pass 1 (GPU0); the GPU1 replay diverged (0.3-2.8 mm) and wrote nothing invalid.  The second half (offset 160) now runs
# teach mode with rendering on GPU1, i.e. its own pass 1 + pass 2 in one process on one GPU.  Then waits for the GPU0
# half (logs/d1v1_pass2_a.log END) and touches runs/PASS2_DONE for the Aliyun puller.  Bounded.
set -u
D=/root/autodl-tmp/tower_sim/datagen_20261020
cd $D
FORCE_GPU=1 DATAGEN_LOCK=$D/datagen2.lock ./run_gen.sh logs/d1v1_pass2_b.log 43200 --mode teach --scenes scenes_train_rand_v1 \
  --offset 160 --images 5hz --image-stride 4 --out runs/d1v1_pass2_b
echo "B_END $(date -u)"
for i in $(seq 1 720); do grep -q '^END' logs/d1v1_pass2_a.log && break; sleep 60; done
echo "PASS2_DONE $(date -u)"
ls runs/d1v1_pass2_a/episodes runs/d1v1_pass2_b/episodes | grep -c hdf5
touch runs/PASS2_DONE
