#!/bin/sh
# usage: round3_job.sh TAG PORT ENV SEED SCENE_JSON   (one closed-loop rollout, 16-step execution; round 3, 2026-10-14)
TAG=$1; PORT=$2; ENV=$3; SEED=$4; S=$5
ID=$(basename "$S" .json)
V2=/nvme4/tower-challenge-training/evaluation/pi05_v2_20261013
P=/nvme4/tower-challenge-training/evaluation/pi05_v3_20261014
SIM=/nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python
cd "$V2" || exit 1
exec $SIM -u closed_loop_v2.py --port "$PORT" --scene "$S" --env "$ENV" --seed "$SEED" \
  --out "$P/closed_loop/$TAG/$ENV/s$SEED/$ID" > "$P/logs/eval/cl_${TAG}_${ENV}_s${SEED}_$ID.log" 2>&1
