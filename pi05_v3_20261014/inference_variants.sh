#!/bin/sh
# usage: inference_variants.sh GPU PORT
# Round 3, 2026-10-14: zero-training inference variants of model A final (the public candidate's parameters).
#   1. offline sampling dump (sampling_offline.py), then kinematic metrics on CPU (sampling_fk.py);
#   2. A final served through V3Candidate without selection, calibrated seeds 0 and 42
#      (seed 42 repeats the 2026-10-13 rollouts: a determinism and serving-path check);
#   3. medoid of 8 samples, calibrated seeds 0 and 42-46;
#   4. release-while-moving rejection with 8 samples, calibrated seeds 0 and 42-46.
GPU=$1; PORT=$2
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v3_20261014
PI=$B/comparison/vendor/openpi/.venv/bin/python
SIM=$B/evaluation/simulation/.venv/bin/python
A=pi05v2_A_long_s42_20261013
cd "$P" || exit 1
mkdir -p logs/eval offline
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=$GPU $PI -u sampling_offline.py --run $A --checkpoint final > "logs/eval/sampling_$A.log" 2>&1
$SIM -u sampling_fk.py "offline/sampling_${A}__final_n8.npz" > "logs/eval/sampling_fk_$A.log" 2>&1 &
/bin/sh "$P/eval_config.sh" "$GPU" $A final "$PORT" none 1 "0 42" no
/bin/sh "$P/eval_config.sh" "$GPU" $A final "$PORT" medoid 8 "0 42 43 44 45 46" no
/bin/sh "$P/eval_config.sh" "$GPU" $A final "$PORT" reject 8 "0 42 43 44 45 46" no
wait
date -u > "logs/eval/inference_variants.done"
