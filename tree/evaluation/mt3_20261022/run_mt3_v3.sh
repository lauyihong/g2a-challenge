#!/bin/sh
# usage: run_mt3_v3.sh GPUS TRAINER NAME [trainer arguments...]       (mt3 continued training, v3 2026-10-23 ~05:40Z)
# Copy-and-extend of run_mt3.sh / run_mt3_v2.sh (both unchanged). User decision 2026-10-23 ~05:40Z: run A / A+ on GPUs
# 0,1,2,3; run B on GPUs 5,6 (GPU4 keeps mt2lcs/mt2i30, GPU7 serves the eval-only MT2 replica endpoint).
#   GPUS / TRAINER allowed:  0,1,2,3 / mix      (CPUs NUMA node 0)
#                            1       / mix      (CPUs NUMA node 0; single-GPU fallback for run A)
#                            5,6     / mix_v2   (CPUs NUMA node 1; mix_v2 = comparison_mt/train_mt_v2_mix_v2.py, whose
#                                                only change is that GPU6 may be in --allowed-gpus)
#                            5       / mix_v2   (CPUs NUMA node 1; GPU5-only diagnostics are not run through here)
#   mix = comparison_mt/train_mt_v2_mix.py (unchanged).
# Refuses if any of the GPUs has a compute process or > 1 GiB used (the trainer checks again before JAX starts and
# after, by UUID). Runs from the training root; log appended to evaluation/mt3_20261022/logs/NAME.log.
GPUS=$1; TR=$2; NAME=$3
[ -n "$GPUS" ] && [ -n "$TR" ] && [ -n "$NAME" ] || { sed -n 2,13p "$0"; exit 2; }
shift 3
case "$GPUS/$TR" in
  0,1,2,3/mix) CPUS=0-47,96-143 ;;
  1/mix) CPUS=0-47,96-143 ;;
  5,6/mix_v2|5/mix_v2) CPUS=48-95,144-191 ;;
  *) echo "run_mt3_v3.sh: GPU set / trainer $GPUS/$TR not allowed" >&2; exit 2 ;;
esac
case "$TR" in
  mix) TRAINER=comparison_mt/train_mt_v2_mix.py ;;
  mix_v2) TRAINER=comparison_mt/train_mt_v2_mix_v2.py ;;
esac
for GPU in $(echo "$GPUS" | tr ',' ' '); do
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") || exit 1
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "run_mt3_v3.sh: GPU$GPU already has a compute process" >&2; exit 3
  fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
  [ "$USED" -le 1024 ] || { echo "run_mt3_v3.sh: GPU$GPU has $USED MiB in use" >&2; exit 3; }
done
cd /nvme4/tower-challenge-training || exit 1
[ -f "$TRAINER" ] || { echo "run_mt3_v3.sh: $TRAINER missing" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$GPUS
unset JAX_PLATFORMS MT2_CPU_DEVICES
mkdir -p evaluation/mt3_20261022/logs
exec taskset -c "$CPUS" comparison/vendor/openpi/.venv/bin/python -u "$TRAINER" --allowed-gpus "$GPUS" \
  --name "$NAME" "$@" >> "evaluation/mt3_20261022/logs/$NAME.log" 2>&1
