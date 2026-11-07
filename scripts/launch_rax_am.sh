#!/bin/bash
# Start the RAX-AM backends and one dispatcher exactly as they ran during the official evaluation
# (commands copied from the systemd units in env/systemd/). CPU only.
# usage: scripts/launch_rax_am.sh v6b|v6d        (needs /nvme4/tower-challenge-training -> tree/, see README)
set -eu
BUILD=${1:?usage: launch_rax_am.sh v6b|v6d}
B=/nvme4/tower-challenge-training
PY=$B/.venv/bin/python
LOG=${LOG_DIR:-/tmp/tower_review_logs}; mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
T123_TRACK=$B/deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json
T42_TRACK=$B/rax_policy_20261024/ref/official/official_track_task4-2_30hz.json
T43_TRACK=$B/rax_policy_20261024/ref/official/official_track_task4-3_30hz.json
T52_TRACK=$B/deployment/task_t45_20261023/tracks/official/official_track_task5-2_30hz.json
T53_TRACK=$B/deployment/task_t45_20261023/tracks/official/official_track_task5-3_30hz.json
start() { name=$1; dir=$2; shift 2; (cd "$dir" && nohup "$@" > "$LOG/$name.log" 2>&1 &); echo "started $name"; }

# Tasks 1-3 (shared by v6b and v6d), :9711
start t123-v4 $B/rax_am_20261029/v3 $PY -I -B $B/rax_am_20261029/v3/shim/serve_am_t123.py --key t123-v4 \
  --policy-id task123-rax-am-v4 --port 9711 --bundle $B/rax_am_20261029/v3/bundles/raxam-t123-v4 \
  --track $T123_TRACK --track-sha 3bb8d1b78ffd4849161cd1dccbc1b6f45188ea0e8ebcbec9d4a1d1ba41e81357
# Task 5 (shared by v6b and v6d), :9756 and :9791
start t5v6-2 $B/rax_am_20261029/v5/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v5/shim/serve_raxam_t5.py --key t5v6-2 \
  --policy-id task5-2-rax-am-v3 --port 9756 --bundle $B/rax_am_20261029/v5/bundles/rax-am-t5-v2s.6 \
  --track $T52_TRACK --track-sha 3fb1d885333dc46499382346049e8c44e44258c0ba0a098cd6e08d812fdfa11b
start t5v9c-3 $B/rax_am_20261029/v6/check/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v6/check/shim/serve_raxam_t5.py --key t5v9c-3 \
  --policy-id task5-3-rax-am-v4c --port 9791 --bundle $B/rax_am_20261029/v6/bundles/rax-am-t5-v2s.9c-h \
  --track $T53_TRACK --track-sha c4ccc3dd74ac66c4d4ea431418e5a9b57a0992e3540f9e577c56d572bee52ab5
# Task 4: the only difference between v6b and v6d
if [ "$BUILD" = v6b ]; then
  start t4v2-4-2 $B/rax_am_20261029/v4/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v4/shim/serve_t4am.py --key t4v2-4-2 \
    --policy-id task4-2-rax-am-v2 --port 9750 --bundle $B/rax_am_20261029/v4/bundles/rax-am-t4-v2 \
    --track $T42_TRACK --track-sha 514b40e36691e6209b9c4c72eca838d9890b624685ea8578becc8c85e7974aa2 --selector-mode learned
  start t4v2-4-3 $B/rax_am_20261029/v4/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v4/shim/serve_t4am.py --key t4v2-4-3 \
    --policy-id task4-3-rax-am-v2 --port 9751 --bundle $B/rax_am_20261029/v4/bundles/rax-am-t4-v2 \
    --track $T43_TRACK --track-sha db4c7eedc82f1069a3dde0ce804adc3bf5e04c1c9468c9f109a056dc63f7a25c --selector-mode learned
  PORT=9262
elif [ "$BUILD" = v6d ]; then
  start t4v6-4-2 $B/rax_am_20261029/v6/check/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v6/check/shim/serve_t4am.py --key t4v6-4-2 \
    --policy-id task4-2-rax-am-v3 --port 9795 --bundle $B/rax_am_20261029/v6/bundles/rax-am-t4-v7p-m \
    --track $T42_TRACK --track-sha 514b40e36691e6209b9c4c72eca838d9890b624685ea8578becc8c85e7974aa2 --selector-mode learned
  start t4v6-4-3 $B/rax_am_20261029/v6/check/shim nice -n 10 $PY -I -B $B/rax_am_20261029/v6/check/shim/serve_t4am.py --key t4v6-4-3 \
    --policy-id task4-3-rax-am-v3 --port 9796 --bundle $B/rax_am_20261029/v6/bundles/rax-am-t4-v7p-m \
    --track $T43_TRACK --track-sha db4c7eedc82f1069a3dde0ce804adc3bf5e04c1c9468c9f109a056dc63f7a25c --selector-mode learned
  PORT=9496
else
  echo "unknown build $BUILD" >&2; exit 2
fi
sleep 5
# The dispatcher checks every backend identity at start-up and refuses to run on a mismatch.
start all10-$BUILD $B/rax_am_20261029/v6/all10am nice -n 10 $PY -u $B/rax_am_20261029/v6/all10am/all10am_dispatch.py --build $BUILD --port $PORT
echo "dispatcher for $BUILD on ws://127.0.0.1:$PORT (tower-infer-v1 protocol); logs in $LOG"
