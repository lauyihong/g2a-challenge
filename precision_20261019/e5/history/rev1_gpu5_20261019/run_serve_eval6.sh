#!/bin/sh
# Evaluation-only serve_v6 launcher (E5 inference modes, 2026-10-19). Localhost only (serve_v6 binds 127.0.0.1);
# never routed through the public gateway. Same environment as run_serve_eval4.sh plus the GPU guards below.
# usage: run_serve_eval6.sh GPU KEY RUN CHECKPOINT POLICY_ID PORT DONE_HOLD_STEPS MEM_FRACTION INFERENCE_MODE
#   INFERENCE_MODE: sample10 | zero1 | steps1 | mean8
# Guards (refuse to start, exit 3):
#   GPU6/GPU7       always (production E1/E2 endpoints);
#   GPU0-GPU4       unless E5_ALLOW_GPU=<that GPU> is exported (reserved for MT v2) AND the GPU has no compute process;
#   any GPU         free memory below MEM_FRACTION x total + 1 GiB; PORT already listening.
# GPU5 lock: on GPU5 the server runs under a SHARED non-blocking flock on evaluation/precision_20261019/gpu5.lock,
#   so eval servers can coexist but never overlap an exclusive GPU5 job (offline runs); it fails at once if one holds it.
#   Set E5_LOCK=none only when the caller already holds that lock (the e5 smoke wrapper does).
# Logs: e5/serve/KEY.log; manifest e5/serve/KEY_manifest.json; obslog e5/serve/obslog/KEY.jsonl.
set -u
[ $# -eq 9 ] || { echo "usage: $0 GPU KEY RUN CK PID PORT HOLD MEM MODE" >&2; exit 2; }
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; HOLD=$7; MEM=$8; MODE=$9
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/e5
LOCK=${E5_LOCK:-$B/evaluation/precision_20261019/gpu5.lock}
case "$MODE" in sample10|zero1|steps1|mean8) ;; *) echo "bad mode $MODE" >&2; exit 2;; esac
case "$GPU" in
  6|7) echo "GPU$GPU refused: production endpoints" >&2; exit 3;;
  0|1|2|3|4)
    [ "${E5_ALLOW_GPU:-}" = "$GPU" ] || { echo "GPU$GPU refused: reserved for MT v2 (export E5_ALLOW_GPU=$GPU to override once it is free)" >&2; exit 3; }
    UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU")
    if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then echo "GPU$GPU busy" >&2; exit 3; fi;;
  5) ;;
  *) echo "bad GPU $GPU" >&2; exit 2;;
esac
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPU")
NEED=$(awk -v m="$MEM" -v t="$TOTAL" 'BEGIN{printf "%d", m*t+1024}')
[ "$FREE" -ge "$NEED" ] || { echo "GPU$GPU has ${FREE} MiB free, needs ${NEED} MiB" >&2; exit 3; }
if ss -ltn | grep -q "[:.]$PORT "; then echo "port $PORT already listening" >&2; exit 3; fi
cd "$B" || exit 1
umask 077
mkdir -p "$D/serve" "$D/tmp"
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
PY=$B/comparison/vendor/openpi/.venv/bin/python
if [ "$GPU" = 5 ] && [ "$LOCK" != none ]; then
  exec flock -n -s "$LOCK" $PY -u $D/serve_v6.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" --port "$PORT" \
    --done-hold "$HOLD" --inference-mode "$MODE" >> "$D/serve/$KEY.log" 2>&1
fi
exec $PY -u $D/serve_v6.py --key "$KEY" --run "$RUN" --checkpoint "$CK" --policy-id "$PID" --port "$PORT" \
  --done-hold "$HOLD" --inference-mode "$MODE" >> "$D/serve/$KEY.log" 2>&1
