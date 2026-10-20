#!/bin/sh
# usage: run_serve6_prod.sh GPU KEY RUN CK POLICY_ID PORT HOLD MEM MODE
# Production (official-evaluation) endpoint for a pi0.5 Task3-2 model through serve_v6.py (serve_v4 + --inference-mode;
# camfix, events counters, done-hold). Localhost only; public only via the path-protected gateway route added by the user.
# GPU6/GPU7 headroom next to the e1hc/e2hc services: JAX preallocation off, memory fraction MEM.
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; HOLD=$7; MEM=$8; MODE=$9
B=/nvme4/tower-challenge-training; D=$B/evaluation/precision_20261019/e5; L=$B/deployment/task32_v6_20261020/logs
case "$GPU" in 6|7) ;; *) echo "GPU6/7 headroom only" >&2; exit 2 ;; esac
mkdir -p "$L" "$D/tmp"; cd "$B" || exit 1; umask 077
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
exec comparison/vendor/openpi/.venv/bin/python -u $D/serve_v6.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" \
  --port "$PORT" --done-hold "$HOLD" --inference-mode "$MODE" >> "$L/$KEY.log" 2>&1
