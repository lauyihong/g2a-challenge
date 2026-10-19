#!/bin/sh
# usage: post_eval3.sh GPU RUN PORT TRAINING_UNIT
# Round-3 evaluation of a run's best and final parameters on one GPU once its training unit has ended:
#   offline metrics on recorded validation data (eval_offline_v3.py) and the offline sampling dump of the final;
#   frozen environment, seed 42, 7 scenes (pre-grasp behaviour only);
#   calibrated environment, seeds 0 (the official reset seed) and 42-46, 7 scenes.
GPU=$1; RUN=$2; PORT=$3; UNIT=$4
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v3_20261014
PI=$B/comparison/vendor/openpi/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs/eval offline
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$GPU
while systemctl is-active -q "$UNIT"; do sleep 30; done
sleep 20
BEST_STEP=none
for CK in best final; do
  META=$B/comparison/runs/$RUN/${CK}_metrics.json
  [ -f "$META" ] || continue
  STEP=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['step'])" "$META")
  if [ "$CK" = best ]; then BEST_STEP=$STEP; fi
  if [ "$CK" = final ] && [ "$STEP" = "$BEST_STEP" ]; then echo "final step $STEP equals best" > "logs/eval/${RUN}__final.skip"; continue; fi
  $PI -u eval_offline_v3.py --run "$RUN" --checkpoint $CK > "logs/eval/offline_${RUN}__$CK.log" 2>&1
  /bin/sh "$P/eval_config.sh" "$GPU" "$RUN" "$CK" "$PORT" none 1 "0 42 43 44 45 46" yes
done
if [ -f "$B/comparison/runs/$RUN/final_metrics.json" ]; then
  $PI -u sampling_offline.py --run "$RUN" --checkpoint final > "logs/eval/sampling_${RUN}.log" 2>&1
fi
date -u > "logs/eval/post_eval3_$RUN.done"
