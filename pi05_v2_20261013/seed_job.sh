#!/bin/sh
# usage: seed_job.sh CHECKPOINT PORT CHUNK SEED SCENE_JSON   (one calibrated-environment rollout of run A)
CK=$1; PORT=$2; CHUNK=$3; SEED=$4; S=$5
ID=$(basename "$S" .json)
SIM=/nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python
exec $SIM -u closed_loop_v2.py --port "$PORT" --scene "$S" --env calibrated --seed "$SEED" --chunk "$CHUNK" \
  --out "closed_loop_seeds/pi05v2_A_long_s42_20261013__$CK/c$CHUNK/s$SEED/$ID" > "logs/seeds/${CK}_c${CHUNK}_s${SEED}_$ID.log" 2>&1
