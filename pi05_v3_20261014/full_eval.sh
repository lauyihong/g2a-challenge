#!/bin/sh
# usage: full_eval.sh GPU RUN CHECKPOINT PORT "SEEDS"   (round 3, 2026-10-14)
# Same configuration and scenes as eval_config.sh (plain inference, calibrated environment), but every rollout runs
# the whole 210 s (closed_loop_v3.py --full) instead of stopping at the first local success, as official episodes do.
GPU=$1; RUN=$2; CK=$3; PORT=$4; SEEDS=$5
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v3_20261014; V2=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python
SIM=$B/evaluation/simulation/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs/full closed_loop_full
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$GPU
TAG=${RUN}__${CK}
$PI -u policy_server_v3.py --run "$RUN" --checkpoint "$CK" --port "$PORT" > "logs/full/server_$TAG.log" 2>&1 &
SERVER=$!
n=0
until grep -q READY_LOCALHOST "logs/full/server_$TAG.log"; do
  sleep 5; n=$((n+1))
  if [ $n -gt 120 ] || ! kill -0 $SERVER 2>/dev/null; then break; fi
done
if grep -q READY_LOCALHOST "logs/full/server_$TAG.log"; then
  : > "logs/full/jobs_$TAG.txt"
  for SEED in $SEEDS; do for S in "$V2"/scenes/*.json; do
    ID=$(basename "$S" .json)
    echo "$SIM -u $P/closed_loop_v3.py --full --port $PORT --scene $S --env calibrated --seed $SEED --out $P/closed_loop_full/$TAG/calibrated/s$SEED/$ID > $P/logs/full/cl_${TAG}_s${SEED}_$ID.log 2>&1" >> "logs/full/jobs_$TAG.txt"
  done; done
  xargs -P 14 -I CMD sh -c CMD < "logs/full/jobs_$TAG.txt"
else
  echo "server did not become ready" > "logs/full/$TAG.failed"
fi
kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
date -u > "logs/full/$TAG.done"
