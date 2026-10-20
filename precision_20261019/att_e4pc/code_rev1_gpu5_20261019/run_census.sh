#!/bin/sh
# usage: run_census.sh [LABEL ...]            (ATT-census, 2026-10-19; default labels: E1 E3 G42 E4)
# One GPU5 job per model, each under the shared GPU5 flock (waits up to 2 h for it), each with a 30 min timeout.
# Checks after taking the lock that GPU5 has >= 25 GiB free. GPU5 only, JAX preallocation off, memory fraction 0.25.
# Never touches GPU0-4/6/7 or any service. Logs: logs/census_<LABEL>.log; results: results/census_<LABEL>.{json,npz}.
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
LOCK=/nvme4/tower-challenge-training/evaluation/precision_20261019/gpu5.lock
PY=/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python
RUNS=/nvme4/tower-challenge-training/comparison/runs
[ $# -gt 0 ] || set -- E1 E3 G42 E4
cd /nvme4/tower-challenge-training || exit 1
mkdir -p "$D/logs" "$D/tmp" "$D/results"
export CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR="$D/tmp"
status=0
for LABEL in "$@"; do
  case "$LABEL" in
    E1)  RUN=pi05v3_G_events_s42_cont7500_lr5e6_20261015 ;;
    E3)  RUN=pi05v5_G_events_sf_s42_cont7500_lr5e6_20261015 ;;
    G42) RUN=pi05v3_G_events_s42_20261014 ;;
    E4)  RUN=pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017 ;;
    *) echo "unknown label $LABEL" >&2; exit 2 ;;
  esac
  [ -d "$RUNS/$RUN" ] || { echo "missing run $RUN" >&2; exit 2; }
  echo "$(date -u +%FT%TZ) waiting for GPU5 lock ($LABEL)" >> "$D/logs/census_$LABEL.log"
  flock -w 7200 "$LOCK" sh -c '
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5) || exit 4
    if [ "$free" -lt 25600 ]; then echo "GPU5 has only ${free} MiB free" >&2; exit 3; fi
    echo "$(date -u +%FT%TZ) lock taken, GPU5 free ${free} MiB"
    exec timeout 1800 "$0" -u "$1/run_census.py" --run "$2" --checkpoint final --label "$3"
  ' "$PY" "$D" "$RUN" "$LABEL" >> "$D/logs/census_$LABEL.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) $LABEL exit $rc" >> "$D/logs/census_$LABEL.log"
  [ $rc -eq 0 ] || status=$rc
done
"$PY" "$D/census_report.py" >> "$D/logs/census_report.log" 2>&1 || status=$?
exit $status
