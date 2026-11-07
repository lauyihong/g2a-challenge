#!/bin/sh
# Start the MT3a2 pi0.5 server as it ran during the official evaluation of
# task123-pi05-MT3a2-final-mean8-camfix-interp30-v1-hk.
# During the evaluation it was launched by deployment/gpu4_rehost_20261024/run_mt3_gpu4.sh a2 (kept unchanged in tree/),
# which pins physical GPU 4 of our server through gpu4_mt3_wrap.py (a GPU-sharing guard; not part of the model identity).
# This script runs the same server with the same arguments and environment, without that machine-specific guard.
# Needs: one GPU with >= 24 GB free, the openpi venv (README section 3), and the official TOWER-SimData HDF5 files under
# data/data/<task>/ (the server opens 3 training episodes per task at start-up to check the camera orientation).
set -eu
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt2_20261020
TRACK=$B/deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json
[ "$(sha256sum "$TRACK" | cut -d' ' -f1)" = 3bb8d1b78ffd4849161cd1dccbc1b6f45188ea0e8ebcbec9d4a1d1ba41e81357 ] || { echo "track sha differs" >&2; exit 2; }
cd "$B"
mkdir -p "$D/serve" "$D/tmp"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-.22} XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
exec $B/comparison/vendor/openpi/.venv/bin/python -u $D/serve_mt3_30hz_v2.py --key pi05-mt3a2i30 \
  --policy-id task123-pi05-MT3a2-final-mean8-camfix-interp30-v1 --port 9268 \
  --run pi05mt3a2_t123_events_offsets_s42_20261023 --checkpoint final --inference-mode mean8 --schedule a --track $TRACK
