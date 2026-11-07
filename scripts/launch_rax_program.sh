#!/bin/bash
# Start the RAX program backends and dispatcher exactly as they ran during the official evaluation of
# all10-rax-program-v1-hk (commands copied from env/systemd/). CPU only.
set -eu
B=/nvme4/tower-challenge-training
PY=$B/.venv/bin/python
LOG=${LOG_DIR:-/tmp/tower_review_logs}; mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
start() { name=$1; dir=$2; shift 2; (cd "$dir" && nohup "$@" > "$LOG/$name.log" 2>&1 &); echo "started $name"; }
start rax-t123-v4 $B/rax_t123_20261027 $PY -I -B $B/rax_t123_20261027/shim/serve_program_t123.py --key t123-i30-v4 \
  --policy-id task123-rax-program-rax-t123-v4 --port 9482 --bundle $B/rax_t123_20261027/bundles/rax-t123-v4 \
  --track $B/deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json \
  --track-sha 3bb8d1b78ffd4849161cd1dccbc1b6f45188ea0e8ebcbec9d4a1d1ba41e81357
start rax-t4-2-v3 $B/rax_policy_20261024 $PY -I -B $B/rax_policy_20261024/shim/serve_program_t4.py --key t4-2i30-v3 \
  --policy-id task4-2-rax-program-v3 --port 9462 --bundle $B/rax_policy_20261024/bundles/rax-t4-v3 \
  --track $B/rax_policy_20261024/ref/official/official_track_task4-2_30hz.json \
  --track-sha 514b40e36691e6209b9c4c72eca838d9890b624685ea8578becc8c85e7974aa2
start rax-t4-3-v4 $B/rax_policy_20261024 $PY -I -B $B/rax_policy_20261024/shim/serve_program_t4.py --key t4-3i30-v4 \
  --policy-id task4-3-rax-program-v4 --port 9464 --bundle $B/rax_policy_20261024/bundles/rax-t4-v4 \
  --track $B/rax_policy_20261024/ref/official/official_track_task4-3_30hz.json \
  --track-sha db4c7eedc82f1069a3dde0ce804adc3bf5e04c1c9468c9f109a056dc63f7a25c
start rax-t5-2-v3 $B/rax_t5_20261026 $PY -I -B $B/rax_t5_20261026/shim/serve_program_t5.py --key t5-2i30-v3 \
  --policy-id task5-2-rax-program-rax-t5-v3 --port 9470 --bundle $B/rax_t5_20261026/bundles/rax-t5-v3 \
  --track $B/deployment/task_t45_20261023/tracks/official/official_track_task5-2_30hz.json \
  --track-sha 3fb1d885333dc46499382346049e8c44e44258c0ba0a098cd6e08d812fdfa11b
start rax-t5-3-v3 $B/rax_t5_20261026 $PY -I -B $B/rax_t5_20261026/shim/serve_program_t5.py --key t5-3i30-v3 \
  --policy-id task5-3-rax-program-rax-t5-v3 --port 9471 --bundle $B/rax_t5_20261026/bundles/rax-t5-v3 \
  --track $B/deployment/task_t45_20261023/tracks/official/official_track_task5-3_30hz.json \
  --track-sha c4ccc3dd74ac66c4d4ea431418e5a9b57a0992e3540f9e577c56d572bee52ab5
sleep 5
start rax-all10 $B/monitor_20261028/allten $PY -u $B/monitor_20261028/allten/all10_dispatch.py --port 9495
echo "dispatcher on ws://127.0.0.1:9495; logs in $LOG"
