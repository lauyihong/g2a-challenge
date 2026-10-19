#!/bin/sh
# usage: eval_config.sh GPU RUN CHECKPOINT PORT SELECTION SAMPLES "SEEDS" FROZEN(yes|no)
# Serves one configuration on localhost (policy_server_v3.py) and runs the 7 validation scenes:
# calibrated environment for every seed in SEEDS, plus the frozen environment at seed 42 if FROZEN=yes.
# Round 3, 2026-10-14. Local proxy only; nothing here is an official result.
GPU=$1; RUN=$2; CK=$3; PORT=$4; SEL=$5; N=$6; SEEDS=$7; FROZEN=$8
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v3_20261014; V2=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python
cd "$P" || exit 1
mkdir -p logs/eval closed_loop
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$GPU
TAG=${RUN}__${CK}
[ "$SEL" != none ] && TAG=${TAG}__${SEL}${N}
$PI -u policy_server_v3.py --run "$RUN" --checkpoint "$CK" --port "$PORT" --selection "$SEL" --samples "$N" > "logs/eval/server_$TAG.log" 2>&1 &
SERVER=$!
n=0
until grep -q READY_LOCALHOST "logs/eval/server_$TAG.log"; do
  sleep 5; n=$((n+1))
  if [ $n -gt 120 ] || ! kill -0 $SERVER 2>/dev/null; then break; fi
done
if grep -q READY_LOCALHOST "logs/eval/server_$TAG.log"; then
  : > "logs/eval/jobs_$TAG.txt"
  if [ "$FROZEN" = yes ]; then for S in "$V2"/scenes/*.json; do echo "$TAG $PORT frozen 42 $S" >> "logs/eval/jobs_$TAG.txt"; done; fi
  for SEED in $SEEDS; do for S in "$V2"/scenes/*.json; do echo "$TAG $PORT calibrated $SEED $S" >> "logs/eval/jobs_$TAG.txt"; done; done
  xargs -P 14 -L 1 /bin/sh "$P/round3_job.sh" < "logs/eval/jobs_$TAG.txt"
else
  echo "server did not become ready" > "logs/eval/$TAG.failed"
fi
kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
date -u > "logs/eval/$TAG.done"
