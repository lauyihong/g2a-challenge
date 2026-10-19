#!/bin/sh
# usage: run_serve3.sh GPU KEY RUN CHECKPOINT POLICY_ID PORT [DONE_HOLD_STEPS]
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; HOLD=${7:-0}
D=/nvme4/tower-challenge-training/deployment/task32_v3_20261014
cd /nvme4/tower-challenge-training || exit 1
umask 077
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=.60
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec comparison/vendor/openpi/.venv/bin/python -u $D/serve_v3.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" --port "$PORT" --done-hold "$HOLD" >> "$D/$KEY.log" 2>&1
