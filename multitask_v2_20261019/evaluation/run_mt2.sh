#!/bin/sh
# usage: run_mt2.sh GPUS NAME [train_mt_v2.py arguments...]          (multi-task v2, 2026-10-19)
# GPUS = comma list of nvidia-smi indices from 0-4 (GPU5 serves tower-mt-camfix, GPU6/7 the official Task3-2 models:
# never used). Refuses if any chosen GPU has a compute process (train_mt_v2.py checks again before JAX starts and
# after, by UUID). CPU threads are pinned to the NUMA node of the GPUs (0-3: node 0, 4: node 1; a list mixing GPU4
# with GPU0-3, e.g. 0,1,3,4 while GPU2 is taken by another project, gets all CPUs). Runs from the training root; log
# appended to evaluation/mt_v2_20261019/logs/NAME.log; temp/caches under evaluation/mt_v2_20261019/tmp.
GPUS=$1; NAME=$2; shift 2
[ -n "$GPUS" ] && [ -n "$NAME" ] || { sed -n 2,7p "$0"; exit 2; }
for g in $(echo "$GPUS" | tr ',' ' '); do
  case "$g" in 0|1|2|3|4) ;; *) echo "run_mt2.sh: GPU $g not allowed (0-4 only)" >&2; exit 2 ;; esac
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") || exit 1
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "run_mt2.sh: GPU$g already has a compute process" >&2; exit 3
  fi
done
case "$GPUS" in
  4) CPUS=48-95,144-191 ;;
  *4*) CPUS=0-191 ;;
  *) CPUS=0-47,96-143 ;;
esac
cd /nvme4/tower-challenge-training || exit 1
export CUDA_VISIBLE_DEVICES=$GPUS
unset JAX_PLATFORMS MT2_CPU_DEVICES
mkdir -p evaluation/mt_v2_20261019/logs
exec taskset -c "$CPUS" comparison/vendor/openpi/.venv/bin/python -u comparison_mt/train_mt_v2.py --name "$NAME" "$@" \
  >> "evaluation/mt_v2_20261019/logs/$NAME.log" 2>&1
