#!/bin/sh
# usage: run_serve4_camfix.sh GPU KEY RUN CHECKPOINT POLICY_ID PORT DONE_HOLD_STEPS MEM_FRACTION
# Same environment as run_serve4.sh; runs serve_v4.py (serve_v3.py + the training data's camera orientation).
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; HOLD=$7; MEM=$8
D=/nvme4/tower-challenge-training/deployment/task32_v4_20261016
cd /nvme4/tower-challenge-training || exit 1
umask 077
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec comparison/vendor/openpi/.venv/bin/python -u $D/serve_v4.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" --port "$PORT" --done-hold "$HOLD" >> "$D/$KEY.log" 2>&1
