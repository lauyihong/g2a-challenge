#!/bin/sh
# usage: extra_seeds.sh GPU RUN PORT WAIT_UNIT   (round 3, second stage, 2026-10-14)
# After WAIT_UNIT (the run's post-evaluation, or 'none') ends: the run's final parameters, plain inference,
# calibrated environment, 7 scenes x seeds 47-53, so every model has 91 rollouts (seeds 0, 42-53) for the
# morning comparison. Pre-registered after none of the inference variants beat plain A locally.
GPU=$1; RUN=$2; PORT=$3; WAIT=$4
P=/nvme4/tower-challenge-training/evaluation/pi05_v3_20261014
cd "$P" || exit 1
if [ "$WAIT" != none ]; then while systemctl is-active -q "$WAIT"; do sleep 30; done; sleep 10; fi
[ -f "/nvme4/tower-challenge-training/comparison/runs/$RUN/final_metrics.json" ] || { echo "no final parameters" > "logs/eval/extra_$RUN.failed"; exit 1; }
/bin/sh "$P/eval_config.sh" "$GPU" "$RUN" final "$PORT" none 1 "47 48 49 50 51 52 53" no
date -u > "logs/eval/extra_$RUN.done"
