#!/bin/bash
# rax-t5-20261026 (AMEND5 order): smoke test of the renderer / lighting, the official-10-case subset first
# (E2 rep-00 scenes + lighting), videos, then the rest of the pre-registered runs. Every job under run_job.sh.
# usage: queue_videos.sh BUNDLE
cd /root/autodl-tmp/tower_sim/rax_t5_20261026
N=$1
P=/root/autodl-tmp/tower_sim/rax_t5_20261026/bundles/$N
TR=/root/autodl-tmp/tower_sim/eval_latest_20261025/t5/tracks
(cd bundles/$N && sha256sum -c ../$N.sha256 --quiet) || { echo "bundle sha mismatch"; exit 2; }
R00=nominal_00,lightweight_00,heavy_00,uneven_00,slippery_00,high_friction_00,shifted_00,irregular_00,combined_00
R01=nominal_01,lightweight_01,heavy_01,uneven_01,slippery_01,high_friction_01,shifted_01,irregular_01,combined_01
scn() { tools/run_job.sh $1_${2:0:7} 21600 eval/closed_loop_t5_scenes.py --variant $2 --scenes scenes/$3 --select "$4" \
          --policy inproc:$P --tag $1 --track $TR/official_track_${2:0:7}_30hz.json --gpu 1 ${5:-}; }
# 0. smoke (results never used): 6 rendered frames of an explore run; 8 s of a lighting scene
tools/run_job.sh smoke_render 1800 eval/render_runs_t5.py --results results/exv3/task5-2_tower_insertion_2 \
  --scenes lightweight_00 --tag smoke --label "RAX smoke" --max-frames 6
scn smoke_light task5-2_tower_insertion_2 dev_t5_light_v1.json lighting_00 "--seconds 8 --out-root results_smoke"
# 1. E2 rep-00 (one scene per case) and the lighting scenes
for V in task5-3_tower_insertion_3 task5-2_tower_insertion_2; do scn e2a_$N $V dev_t5_v1.json $R00; done
for V in task5-3_tower_insertion_3 task5-2_tower_insertion_2; do scn light_$N $V dev_t5_light_v1.json lighting_00,lighting_01; done
echo "OFFICIAL10_RUNS_DONE $N $(date -u)" >> logs/queue_done.txt
# 2. videos of the official-10-case subset
for V in task5-3_tower_insertion_3 task5-2_tower_insertion_2; do
  tools/run_job.sh render_e2a_${V:0:7} 14400 eval/render_runs_t5.py --results results/e2a_$N/$V --tag official10_$N --label "RAX program $N"
  tools/run_job.sh render_light_${V:0:7} 7200 eval/render_runs_t5.py --results results/light_$N/$V --scenes lighting_00 --tag official10_$N --label "RAX program $N"
done
echo "VIDEOS_DONE $N $(date -u)" >> logs/queue_done.txt
# 3. the rest of the pre-registered RAX runs
tools/run_e1.sh rax:$N v1
for V in task5-3_tower_insertion_3 task5-2_tower_insertion_2; do scn e2b_$N $V dev_t5_v1.json $R01; done
echo "E2_DONE $N $(date -u)" >> logs/queue_done.txt
tools/run_e1.sh rax:$N direct
echo "MAIN_DONE $N $(date -u)" >> logs/queue_done.txt
