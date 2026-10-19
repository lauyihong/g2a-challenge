#!/bin/sh
# Step 1 (2026-10-13): how stable is run A? Calibrated environment, 7 validation scenes.
#   chunk 16: seeds 43-46 for the final and the best-validation parameters (seed 42 exists from the overnight evaluation)
#   chunk 8:  seeds 42-46 for the final parameters (inference-only variant: replan after 8 of the 16 predicted actions)
# No training. Local servers on GPU2/GPU3 only; public endpoints untouched.
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python
RUN=pi05v2_A_long_s42_20261013
cd "$P" || exit 1
mkdir -p logs/seeds closed_loop_seeds
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=2 $PI -u policy_server_v2.py --run $RUN --checkpoint final --port 9170 > logs/seeds/server_final.log 2>&1 &
S1=$!
CUDA_VISIBLE_DEVICES=3 $PI -u policy_server_v2.py --run $RUN --checkpoint best --port 9171 > logs/seeds/server_best.log 2>&1 &
S2=$!
n=0
until grep -q READY_LOCALHOST logs/seeds/server_final.log && grep -q READY_LOCALHOST logs/seeds/server_best.log; do
  sleep 5; n=$((n+1)); if [ $n -gt 120 ]; then echo SERVER_TIMEOUT; kill $S1 $S2; exit 1; fi
done
: > logs/seeds/jobs.txt
for SEED in 43 44 45 46; do for S in scenes/*.json; do
  echo "final 9170 16 $SEED $S" >> logs/seeds/jobs.txt
  echo "best 9171 16 $SEED $S" >> logs/seeds/jobs.txt
done; done
for SEED in 42 43 44 45 46; do for S in scenes/*.json; do echo "final 9170 8 $SEED $S" >> logs/seeds/jobs.txt; done; done
xargs -P 30 -L 1 /bin/sh seed_job.sh < logs/seeds/jobs.txt
kill $S1 $S2 2>/dev/null; wait $S1 $S2 2>/dev/null
date -u > logs/seeds/done
