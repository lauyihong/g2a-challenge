# Source this before any MolmoAct2 work. Keeps all caches off the root disk.
export W=/nvme4/tower-challenge-training/molmoact2_20261020
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$W/hf_home
export HF_HUB_CACHE=$W/hf_home/hub
export UV_CACHE_DIR=$W/uv_cache
export UV_PYTHON_INSTALL_DIR=$W/python
export PIP_CACHE_DIR=$W/pip_cache
export TMPDIR=$W/tmp
export XDG_CACHE_HOME=$W/tmp/xdg_cache
export TORCH_HOME=$W/tmp/torch_home
export TRITON_CACHE_DIR=$W/tmp/triton_cache
export UV=/nvme4/tower-challenge-training/.venv/bin/uv
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
