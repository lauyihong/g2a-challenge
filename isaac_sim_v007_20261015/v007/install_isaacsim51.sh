#!/bin/bash
# Isaac Sim 5.1.0 (the version recorded in every official Task3-2 demo) into its own env on the data disk. 2026-10-15.
# The existing 6.2 venv (/root/autodl-tmp/envs/isaacsim62) is left untouched.
set -e
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache TMPDIR=/root/autodl-tmp/tmp CONDA_PKGS_DIRS=/root/autodl-tmp/conda_pkgs
date -u
/root/miniconda3/bin/conda create -y -p /root/autodl-tmp/envs/py311 python=3.11
/root/autodl-tmp/envs/py311/bin/python -m venv /root/autodl-tmp/envs/isaacsim51
/root/autodl-tmp/envs/isaacsim51/bin/pip install -U pip
/root/autodl-tmp/envs/isaacsim51/bin/pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
/root/autodl-tmp/envs/isaacsim51/bin/pip install h5py scikit-image
/root/autodl-tmp/envs/isaacsim51/bin/pip list 2>/dev/null | grep -iE "^isaacsim |^torch |^h5py " || true
du -sh /root/autodl-tmp/envs/isaacsim51
date -u
echo INSTALL_DONE
