#!/bin/bash
# RAX-AM t5 evaluation queue on AutoDL (same harness / scenes / track files / scorer as the RAX T5 work).
# usage: queue_eval_adl.sh NAME SET POLICY_52|- POLICY_53|-
#   SET nominal : dev_t5_v1 nominal_00 ; nominal2 : nominal_00 + nominal_01
#       ten     : dev_t5_v1 rep00 nine cases + dev_t5_light_v1 lighting_00 (official-style 10 cases)
#       rest    : ten minus nominal_00 (when nominal already ran under the same NAME)
#   POLICY inproc:BUNDLE_DIR | ws:PORT:POLICY_ID
# results: results/NAME_<set>/<variant>/ ; marker lines in logs/queue_done.txt
cd /root/autodl-tmp/tower_sim/rax_am_20261029/t5
NAME=$1; SET=$2; P52=$3; P53=$4
RAX=/root/autodl-tmp/tower_sim/rax_t5_20261026
TR=/root/autodl-tmp/tower_sim/eval_latest_20261025/t5/tracks
OUTR=/root/autodl-tmp/tower_sim/rax_am_20261029/t5/results
R00=nominal_00,lightweight_00,heavy_00,uneven_00,slippery_00,high_friction_00,shifted_00,irregular_00,combined_00
REST=lightweight_00,heavy_00,uneven_00,slippery_00,high_friction_00,shifted_00,irregular_00,combined_00
case $SET in nominal) SEL=nominal_00 ;; nominal2) SEL=nominal_00,nominal_01 ;; ten) SEL=$R00 ;; rest) SEL=$REST ;; *) echo "bad set"; exit 2 ;; esac
for V in task5-2_tower_insertion_2 task5-3_tower_insertion_3; do
  [ $V = task5-2_tower_insertion_2 ] && P=$P52 || P=$P53
  [ "$P" = - ] && continue
  bash tools/run_job_adl.sh ${NAME}_${SET}_${V:0:7} 21600 eval/closed_loop_t5_scenes.py --variant $V --scenes $RAX/scenes/dev_t5_v1.json \
    --select $SEL --policy $P --tag ${NAME}_${SET} --track $TR/official_track_${V:0:7}_30hz.json --gpu 1 --out-root $OUTR
  if [ $SET = ten ] || [ $SET = rest ]; then
    bash tools/run_job_adl.sh ${NAME}_light_${V:0:7} 7200 eval/closed_loop_t5_scenes.py --variant $V --scenes $RAX/scenes/dev_t5_light_v1.json \
      --select lighting_00 --policy $P --tag ${NAME}_light --track $TR/official_track_${V:0:7}_30hz.json --gpu 1 --out-root $OUTR
  fi
done
echo "QUEUE_DONE $NAME $SET $(date -u)" >> logs/queue_done.txt
