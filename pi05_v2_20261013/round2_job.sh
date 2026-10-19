#!/bin/sh
# usage: round2_job.sh TAG PORT ENV SEED SCENE_JSON   (one closed-loop rollout, 16-step execution)
TAG=$1; PORT=$2; ENV=$3; SEED=$4; S=$5
ID=$(basename "$S" .json)
SIM=/nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python
exec $SIM -u closed_loop_v2.py --port "$PORT" --scene "$S" --env "$ENV" --seed "$SEED" \
  --out "closed_loop_round2/$TAG/$ENV/s$SEED/$ID" > "logs/round2/cl_${TAG}_${ENV}_s${SEED}_$ID.log" 2>&1
