#!/bin/sh
# usage: post_eval.sh GPU RUN PORT [TRAINING_UNIT]
# Waits for RUN's training unit to end, then evaluates its best and final parameters on that GPU:
# offline metrics on recorded validation data, then 7 scenes x 2 local environments closed loop.
GPU=$1; RUN=$2; PORT=$3; UNIT=$4
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python; SIM=$B/evaluation/simulation/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs closed_loop offline
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$GPU
if [ -n "$UNIT" ]; then
  while systemctl is-active -q "$UNIT"; do sleep 30; done
  sleep 20
fi
BEST_STEP=none
for CK in best final; do
  META=$B/comparison/runs/$RUN/${CK}_metrics.json
  [ -f "$META" ] || continue
  STEP=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['step'])" "$META")
  TAG=${RUN}__${CK}
  if [ "$CK" = best ]; then BEST_STEP=$STEP; fi
  if [ "$CK" = final ] && [ "$STEP" = "$BEST_STEP" ]; then echo "final step $STEP equals best" > "logs/$TAG.skip"; continue; fi
  $PI -u eval_offline.py --run "$RUN" --checkpoint $CK > "logs/offline_$TAG.log" 2>&1
  $PI -u policy_server_v2.py --run "$RUN" --checkpoint $CK --port "$PORT" > "logs/server_$TAG.log" 2>&1 &
  SERVER=$!
  n=0
  until grep -q READY_LOCALHOST "logs/server_$TAG.log"; do
    sleep 5; n=$((n+1))
    if [ $n -gt 120 ] || ! kill -0 $SERVER 2>/dev/null; then break; fi
  done
  if grep -q READY_LOCALHOST "logs/server_$TAG.log"; then
    for ENV in frozen calibrated; do
      PIDS=""
      for S in scenes/*.json; do
        ID=$(basename "$S" .json)
        $SIM -u closed_loop_v2.py --port "$PORT" --scene "$S" --env $ENV --out "closed_loop/$TAG/$ENV/$ID" > "logs/cl_${TAG}_${ENV}_$ID.log" 2>&1 &
        PIDS="$PIDS $!"
      done
      wait $PIDS
    done
  fi
  kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
done
date -u > "logs/post_eval_$RUN.done"
