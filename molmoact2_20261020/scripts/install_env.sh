#!/bin/bash
# Installs lerobot[molmoact2,training]==0.6.1 + CUDA 12.8 torch into $W/venv (Python 3.12.15, uv-managed under $W/python).
# Default index: Aliyun PyPI (tuna timed out from this host); torch wheels from Aliyun cu128 flat index.
source /nvme4/tower-challenge-training/molmoact2_20261020/scripts/env.sh
set -o pipefail
date -u +"start %FT%TZ"
UV_HTTP_TIMEOUT=180 timeout 3600 $UV pip install --python $W/venv/bin/python \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
  "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" \
  "lerobot[molmoact2,training]==0.6.1" \
  h5py msgpack websockets numpy
rc=$?
date -u +"end %FT%TZ rc=$rc"
exit $rc
