#!/bin/bash
# rax-t5-20261026: run explore scenes for both variants in sequence (one Isaac job at a time, run_job.sh lock + count).
# usage: [PROG=program_dir] queue_dev.sh TAG SELECT [VARIANTS...]
cd /root/autodl-tmp/tower_sim/rax_t5_20261026
TAG=$1; SEL=$2; shift 2
PROG=${PROG:-/root/autodl-tmp/tower_sim/rax_t5_20261026/program}
VS=${*:-task5-3_tower_insertion_3 task5-2_tower_insertion_2}
TR=/root/autodl-tmp/tower_sim/eval_latest_20261025/t5/tracks
for V in $VS; do
  tools/run_job.sh ${TAG}_${V:0:8} 14400 eval/closed_loop_t5_scenes.py --variant $V --scenes scenes/explore_t5_v1.json \
    --select "$SEL" --policy inproc:$PROG --tag $TAG \
    --track $TR/official_track_${V%%_*}_30hz.json --gpu 1
done
echo "QUEUE_DONE $TAG $(date -u)" >> logs/queue_done.txt
