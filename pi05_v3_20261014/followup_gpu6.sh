#!/bin/sh
# usage: followup_gpu6.sh   (round 3, 2026-10-14)
# After inference_variants.sh ends on GPU6: model A final with the element-wise mean of 8 samples,
# calibrated seeds 0 and 42-46 (added after the offline sampling study).
P=/nvme4/tower-challenge-training/evaluation/pi05_v3_20261014
cd "$P" || exit 1
while systemctl is-active -q tower-pi05v3-infvar; do sleep 30; done
sleep 10
/bin/sh "$P/eval_config.sh" 6 pi05v2_A_long_s42_20261013 final 9316 mean 8 "0 42 43 44 45 46" no
date -u > "$P/logs/eval/followup_gpu6.done"
