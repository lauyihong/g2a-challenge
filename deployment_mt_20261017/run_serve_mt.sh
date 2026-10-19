#!/bin/sh
# usage: run_serve_mt.sh GPU KEY POLICY_ID PORT MEM_FRACTION [TRACK] [CHECKPOINT]
# Same environment as deployment/task32_v4_20261016/run_serve4_camfix.sh; runs serve_mt.py (multi-task pi0.5, Task1-3
# six variants, training camera orientation). Listens on 127.0.0.1:PORT only.
#   GPU          one nvidia-smi index; must be idle (< 1 GiB used, no compute process) or serve_mt.py refuses to start
#   KEY          name of the frozen manifest (KEY_manifest.json), log (KEY.log) and obslog/KEY.jsonl next to serve_mt.py
#   MEM_FRACTION XLA_PYTHON_CLIENT_MEM_FRACTION (.60 is enough: ~12.5 GiB params + batch-1 activations)
#   TRACK        track.json to serve (default: official Task3-2 10 Hz track; a Task1-3 evaluation needs the official
#                Task1-3 10 Hz track.json downloaded from the website; bounds and accepted variant ids come from it)
#   CHECKPOINT   best | final (both are step 30000 for pi05mt_t123_s42_20261015)
GPU=$1; KEY=$2; PID=$3; PORT=$4; MEM=$5
TRACK=${6:-/nvme4/tower-challenge-training/closed_loop_20261012/task3-2_track_10hz.json}; CK=${7:-best}
[ -n "$MEM" ] || { echo "usage: $0 GPU KEY POLICY_ID PORT MEM_FRACTION [TRACK] [CHECKPOINT]" >&2; exit 2; }
D=/nvme4/tower-challenge-training/deployment/task_mt_20261017
cd /nvme4/tower-challenge-training || exit 1
umask 077
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec comparison/vendor/openpi/.venv/bin/python -u $D/serve_mt.py --key "$KEY" --policy-id "$PID" --port "$PORT" --track "$TRACK" --checkpoint "$CK" >> "$D/$KEY.log" 2>&1
