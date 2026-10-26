#!/bin/bash
# rax-t5-20261026: the pre-registered RAX runs in order (each job under run_job.sh: own slot lock, machine < 3 Isaac).
#   1. E1 (frozen closed_loop_t5.py, one episode per process, layer v1)  2. E2 (dev_t5_v1, in-process, layer v1)
#   3. E1 layer 'direct' (sensitivity)
# usage: queue_main.sh BUNDLE
cd /root/autodl-tmp/tower_sim/rax_t5_20261026
N=$1
[ -d bundles/$N ] || { echo "no bundle $N"; exit 2; }
(cd bundles/$N && sha256sum -c ../$N.sha256 --quiet) || { echo "bundle sha mismatch"; exit 2; }
[ "$(sha256sum eval/closed_loop_t5_scenes.py | cut -c1-8)" = 5c9876f3 ] || { echo "E2 harness sha differs from AMEND2"; exit 2; }
[ "$(sha256sum eval/e1/closed_loop_t5.py | cut -c1-8)" = a461b93f ] || { echo "E1 harness sha differs"; exit 2; }
tools/run_e1.sh rax:$N v1
TR=/root/autodl-tmp/tower_sim/eval_latest_20261025/t5/tracks
for V in task5-3_tower_insertion_3 task5-2_tower_insertion_2; do
  tools/run_job.sh e2_${N}_${V:0:7} 21600 eval/closed_loop_t5_scenes.py --variant $V --scenes scenes/dev_t5_v1.json \
    --select all --policy inproc:/root/autodl-tmp/tower_sim/rax_t5_20261026/bundles/$N --tag e2_$N \
    --track $TR/official_track_${V%%_*}_30hz.json --gpu 1
done
echo "E2_DONE $N $(date -u)" >> logs/queue_done.txt
tools/run_e1.sh rax:$N direct
echo "MAIN_DONE $N $(date -u)" >> logs/queue_done.txt
