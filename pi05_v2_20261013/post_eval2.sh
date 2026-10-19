#!/bin/sh
# usage: post_eval2.sh GPU RUN PORT [TRAINING_UNIT]
# Second-round evaluation of a run's best and final parameters, on one GPU after training ends:
#   offline metrics on recorded validation data;
#   frozen environment, seed 42, 7 scenes (pre-grasp behaviour only);
#   calibrated environment, seeds 42-46, 7 scenes (grasp and stacking; five seeds because one seed is too noisy).
GPU=$1; RUN=$2; PORT=$3; UNIT=$4
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs/round2 closed_loop_round2 offline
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
  if [ "$CK" = final ] && [ "$STEP" = "$BEST_STEP" ]; then echo "final step $STEP equals best" > "logs/round2/$TAG.skip"; continue; fi
  $PI -u eval_offline.py --run "$RUN" --checkpoint $CK > "logs/round2/offline_$TAG.log" 2>&1
  $PI -u policy_server_v2.py --run "$RUN" --checkpoint $CK --port "$PORT" > "logs/round2/server_$TAG.log" 2>&1 &
  SERVER=$!
  n=0
  until grep -q READY_LOCALHOST "logs/round2/server_$TAG.log"; do
    sleep 5; n=$((n+1))
    if [ $n -gt 120 ] || ! kill -0 $SERVER 2>/dev/null; then break; fi
  done
  if grep -q READY_LOCALHOST "logs/round2/server_$TAG.log"; then
    : > "logs/round2/jobs_$TAG.txt"
    for S in scenes/*.json; do echo "$TAG $PORT frozen 42 $S" >> "logs/round2/jobs_$TAG.txt"; done
    for SEED in 42 43 44 45 46; do for S in scenes/*.json; do echo "$TAG $PORT calibrated $SEED $S" >> "logs/round2/jobs_$TAG.txt"; done; done
    xargs -P 14 -L 1 /bin/sh round2_job.sh < "logs/round2/jobs_$TAG.txt"
  fi
  kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
done
date -u > "logs/round2/post_eval_$RUN.done"
