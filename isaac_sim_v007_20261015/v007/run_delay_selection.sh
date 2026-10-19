#!/bin/bash
# Pre-registered delay-sampling selection on 4 training demos (physics only). See PROJECT_LOG.md.
cd /root/autodl-tmp/tower_sim/v007
for m in zoh_step_start zoh_step_end none; do
  timeout 3000 nice -n 19 /root/autodl-tmp/envs/isaacsim51/bin/python replay_v007.py --episodes 000001,000002,000003,000008 --tag delaysel_$m --delay-mode $m --no-render --gpu 0 > logs/delaysel_$m.log 2>&1
  echo "$m exit $?" >> logs/delaysel_done.txt
done
echo ALL_DONE >> logs/delaysel_done.txt
