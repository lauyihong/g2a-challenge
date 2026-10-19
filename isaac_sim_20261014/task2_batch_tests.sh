#!/bin/bash
set -eu
cd /root/autodl-tmp/tower_sim/replica
while pgrep -f '^bash /root/autodl-tmp/tower_sim/replica/task2_accept.sh' >/dev/null; do sleep 2; done
# No actual policy calls here: separate in-process hold servers on 18880/18881.
bash run.sh batch_runner.py --episodes batch_example.json --tag task2_batch_dummy --workers 2 --gpus 1 --dummy --port 18880 --seconds 210 --video-fps 1 >results/task2_batch_dummy_driver.log 2>&1
bash run.sh batch_runner.py --episodes batch_example.json --tag task2_batch_dummy --workers 2 --gpus 1 --dummy --port 18880 --seconds 210 --video-fps 1 >results/task2_batch_dummy_resume.log 2>&1
bash run.sh closed_loop_fast.py --dummy --port 18882 --gpu 1 --tag task2_video_fresh --seconds 16 --video-fps 1 --video-mode fresh >results/task2_video_fresh.log 2>&1
bash run.sh closed_loop_fast.py --dummy --port 18882 --gpu 1 --tag task2_video_requests --seconds 16 --video-fps 1 --video-mode requests >results/task2_video_requests.log 2>&1
bash run.sh closed_loop_fast.py --dummy --port 18882 --gpu 1 --tag task2_no_video --seconds 16 >results/task2_no_video.log 2>&1
bash run.sh verify_task2.py >results/task2_verify.log 2>&1
