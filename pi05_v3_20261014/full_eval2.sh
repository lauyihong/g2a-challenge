#!/bin/sh
# usage: full_eval2.sh GPU RUN CHECKPOINT PORT "SEEDS" TAG_SUFFIX "SERVER_ARGS" [WAIT_UNIT]   (round 3, 2026-10-14)
# full_eval.sh with extra policy_server_v3.py arguments (e.g. "--done-hold 100") and an optional unit to wait for.
# Every rollout runs the whole 210 s (closed_loop_v3.py --full), calibrated environment, 7 validation scenes.
GPU=$1; RUN=$2; CK=$3; PORT=$4; SEEDS=$5; SUFFIX=$6; SARGS=$7; WAIT=$8
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v3_20261014; V2=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python
SIM=$B/evaluation/simulation/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs/full closed_loop_full
if [ -n "$WAIT" ]; then while systemctl is-active -q "$WAIT"; do sleep 30; done; sleep 10; fi
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$GPU
TAG=${RUN}__${CK}${SUFFIX}
$PI -u policy_server_v3.py --run "$RUN" --checkpoint "$CK" --port "$PORT" $SARGS > "logs/full/server_$TAG.log" 2>&1 &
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
