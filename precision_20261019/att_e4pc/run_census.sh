#!/bin/sh
# usage: run_census.sh [LABEL ...]            (ATT-census, 2026-10-19; default label: G42; known: E1 E3 G42 E4)
# GPU policy of 2026-10-19 18:15 UTC: GPU5 is an official endpoint and is NEVER used; diagnostics run on GPU4 only, and
# only once the main session has created evaluation/precision_20261019/GPU4_OPEN. One GPU4 job per model, each under
# the shared gpu4.lock flock (waits up to 2 h for it), each with a 30 min timeout. After taking the lock it re-checks
# GPU4_OPEN and that GPU4 has >= 25 GiB free. JAX preallocation off, memory fraction 0.25.
# Never touches GPU0-3/5/6/7 or any service. Logs: logs/census_<LABEL>.log; results: results/census_<LABEL>.{json,npz}.
# (E1, E3 and E4 were censused on GPU5 before the policy change; only G42 is outstanding.)
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
P=/nvme4/tower-challenge-training/evaluation/precision_20261019
LOCK=$P/gpu4.lock
PY=/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python
RUNS=/nvme4/tower-challenge-training/comparison/runs
[ $# -gt 0 ] || set -- G42
[ -f "$P/GPU4_OPEN" ] || { echo "run_census.sh: $P/GPU4_OPEN missing (GPU4 not opened by the main session)" >&2; exit 3; }
cd /nvme4/tower-challenge-training || exit 1
mkdir -p "$D/logs" "$D/tmp" "$D/results"
export CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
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
  echo "$(date -u +%FT%TZ) waiting for gpu4.lock ($LABEL)" >> "$D/logs/census_$LABEL.log"
  flock -w 7200 "$LOCK" sh -c '
    [ -f "$4/GPU4_OPEN" ] || { echo "GPU4_OPEN disappeared" >&2; exit 3; }
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 4) || exit 4
    if [ "$free" -lt 25600 ]; then echo "GPU4 has only ${free} MiB free" >&2; exit 3; fi
    echo "$(date -u +%FT%TZ) lock taken, GPU4 free ${free} MiB"
    exec timeout 1800 "$0" -u "$1/run_census.py" --run "$2" --checkpoint final --label "$3"
  ' "$PY" "$D" "$RUN" "$LABEL" "$P" >> "$D/logs/census_$LABEL.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) $LABEL exit $rc" >> "$D/logs/census_$LABEL.log"
  [ $rc -eq 0 ] || status=$rc
done
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" "$D/census_report.py" >> "$D/logs/census_report.log" 2>&1 || status=$?
exit $status
