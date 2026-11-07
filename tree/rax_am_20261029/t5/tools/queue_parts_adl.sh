#!/bin/bash
# RAX-AM t5: run scene parts sequentially on AutoDL, one Isaac job per part (each under run_job_adl.sh: unified
# rax_am_slot.lock, isaac_count < 2, 10 min cooldown after each job). Parts are ';'-separated, each
# "VARIANT_SHORT:scene,scene,..." with VARIANT_SHORT 5-2 | 5-3.
# usage: queue_parts_adl.sh NAME POLICY_52|- POLICY_53|- "5-3:nominal_00,heavy_00;5-2:..."   (manifest scenes/ten_t5_v1.json)
cd /root/autodl-tmp/tower_sim/rax_am_20261029/t5
NAME=$1; P52=$2; P53=$3; PARTS=$4
TR=/root/autodl-tmp/tower_sim/eval_latest_20261025/t5/tracks
OUTR=/root/autodl-tmp/tower_sim/rax_am_20261029/t5/results
MAN=/root/autodl-tmp/tower_sim/rax_am_20261029/t5/scenes/ten_t5_v1.json
i=0
IFS=';' read -ra PS <<< "$PARTS"
for part in "${PS[@]}"; do
  i=$((i + 1))
  vs=${part%%:*}; sel=${part#*:}
  if [ $vs = 5-2 ]; then V=task5-2_tower_insertion_2; P=$P52; else V=task5-3_tower_insertion_3; P=$P53; fi
  [ "$P" = - ] && continue
  bash tools/run_job_adl.sh ${NAME}_p${i}_${V:0:7} 3600 eval/closed_loop_t5_scenes.py --variant $V --scenes $MAN \
    --select $sel --policy $P --tag ${NAME}_p${i} --track $TR/official_track_${V:0:7}_30hz.json --gpu 1 --out-root $OUTR
  echo "PART_DONE $NAME p$i $V $(date -u)" >> logs/queue_done.txt
done
echo "QUEUE_DONE $NAME $(date -u)" >> logs/queue_done.txt
