#!/bin/bash
set -euo pipefail
umask 022
R=/nvme4/tower-challenge-training/rlinf_integration_20261019
PIN=196d40b6dec6f7a4063edee31cfeaa6ca0ee435a
mkdir -p "$R/vendor" "$R/cache" "$R/tmp" "$R/reports" "$R/fixtures" "$R/models"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache" HF_HOME="$R/cache/hf"
export HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
if [ ! -d "$R/vendor/RLinf/.git" ]; then
    git init "$R/vendor/RLinf"
    git -C "$R/vendor/RLinf" remote add origin https://github.com/RLinf/RLinf.git
    git -C "$R/vendor/RLinf" fetch --depth=1 origin "$PIN"
    git -C "$R/vendor/RLinf" checkout --detach FETCH_HEAD
fi
test "$(git -C "$R/vendor/RLinf" rev-parse HEAD)" = "$PIN"
test -z "$(git -C "$R/vendor/RLinf" status --porcelain)"
/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python "$R/preflight.py" > "$R/reports/preflight.json"
cat "$R/reports/preflight.json"
