#!/bin/bash
set -eu
export TMPDIR=/root/autodl-tmp/tmp PIP_CACHE_DIR=/root/autodl-tmp/pip_cache OMNI_KIT_ACCEPT_EULA=YES
mkdir -p "$TMPDIR" /root/autodl-tmp/tower_sim/replica /root/autodl-tmp/tower_sim/replica/results
cd /root/autodl-tmp/tower_sim
date -u
df -h / /root/autodl-tmp
nvidia-smi --query-gpu=name,memory.used --format=csv
find replica -maxdepth 2 -type f
/root/autodl-tmp/envs/isaacsim62/bin/python -u replica/inspect_inputs.py > replica/results/inspect.log 2>&1
