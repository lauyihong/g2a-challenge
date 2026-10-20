#!/bin/bash
set -euo pipefail
R=/nvme4/tower-challenge-training/rlinf_integration_20261019
cd "$R"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache"
exec taskset -c 188-191 /nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python -u "$@"
