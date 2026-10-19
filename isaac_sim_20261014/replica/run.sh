#!/bin/bash
set -eu
export TMPDIR=/root/autodl-tmp/tmp PIP_CACHE_DIR=/root/autodl-tmp/pip_cache OMNI_KIT_ACCEPT_EULA=YES
export XDG_CACHE_HOME=/root/autodl-tmp/cache CUDA_CACHE_PATH=/root/autodl-tmp/cache/cuda
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
cd /root/autodl-tmp/tower_sim/replica
exec /root/autodl-tmp/envs/isaacsim62/bin/python -u "$@"
