#!/bin/sh
# usage: run_e4pc.sh GPU NAME [preflight]                       (E4-PC, 2026-10-19; launched by the MAIN session only)
#   GPU   one of 0, 1, 3, 4. GPU2 (may belong to another project), GPU5 (official evaluation endpoint since
#         2026-10-19 18:15 UTC) and GPU6/7 (production endpoints) are refused.
#   Census decision of 2026-10-19 (results/census_report.json): train_E4_PC = false. Launch only on an explicit user
#   decision that overrides it; GPU4 goes to E6/AUX first and then to the MT v2 control (AGENTS.md 2026-10-19).
#   NAME  run name under comparison/runs/, e.g. pi05v5_G_events_pc3_s42_cont7500_lr5e6_20261021
#   preflight  3 steps (--eval-every 3, final checkpoint only, ~12 GB) on the real optimizer path, then
#              check_preflight_e4pc.py (same GPU): step-1 unweighted loss == E1's, mask stats, restore parity.
#              The preflight run directory is left in place for review; delete it by hand afterwards.
# Refuses unless the GPU is free: no compute process and < 1 GiB used, no active tower-mt2-* unit, and
# MT v2 has priority: GPU0-3 only after comparison_mt/runs/<MT v2 main stage 2>/complete.json exists, GPU4 only after
# the control stage 2 complete.json exists. E4PC_MT2_PRIORITY_WAIVED=yes overrides only that last check (use it only
# on an explicit user decision that MT v2 no longer needs the GPU).
# Training = E1/E4 recipe exactly: init G42@15000, data seed 42, 7500 steps, batch 8, peak lr 5e-6 -> 5e-7 (cosine,
# warmup 100), events counters, eval every 500, best + final checkpoints; + --place-loss-weight 3 with the E4-PC mask.
# Runs detached (nohup + timeout 8 h); log: evaluation/precision_20261019/att_e4pc/logs/NAME.log.
GPU=$1; NAME=$2; MODE=${3:-full}
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
R=/nvme4/tower-challenge-training
PY=$R/comparison/vendor/openpi/.venv/bin/python
MT=$R/comparison_mt/runs
G42=$R/comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params
[ -n "$GPU" ] && [ -n "$NAME" ] || { sed -n 2,19p "$0"; exit 2; }
case "$GPU" in 0|1|3|4) ;; *) echo "run_e4pc.sh: GPU$GPU refused (0/1/3/4 only; 2 = other project, 5 = official endpoint, 6/7 = production)" >&2; exit 2 ;; esac
TRAIN=$("$PY" -c "import json; print(json.load(open('$D/results/census_report.json'))['decision']['train_E4_PC'])" 2>/dev/null)
if [ "$TRAIN" != "True" ] && [ "${E4PC_CENSUS_OVERRIDE:-}" != "yes" ]; then
  echo "run_e4pc.sh: census decision train_E4_PC=$TRAIN; set E4PC_CENSUS_OVERRIDE=yes only on an explicit user decision" >&2; exit 3
fi
case "$MODE" in full|preflight) ;; *) echo "run_e4pc.sh: mode must be full or preflight" >&2; exit 2 ;; esac
case "$NAME" in *[!A-Za-z0-9_.-]*|.*) echo "run_e4pc.sh: bad NAME" >&2; exit 2 ;; esac
[ -e "$R/comparison/runs/$NAME" ] && { echo "run_e4pc.sh: run $NAME exists" >&2; exit 2; }
# MT v2 priority
case "$GPU" in
  4) NEED=$MT/pi05mt2_t123_noevents_s42_stage2_20261019/complete.json; CPUS=48-95,144-191 ;;
  *) NEED=$MT/pi05mt2_t123_events_s42_stage2_20261019/complete.json;   CPUS=0-47,96-143 ;;
esac
if [ ! -f "$NEED" ] && [ "${E4PC_MT2_PRIORITY_WAIVED:-}" != "yes" ]; then
  echo "run_e4pc.sh: MT v2 has priority on GPU$GPU ($NEED missing)" >&2; exit 3
fi
if systemctl list-units --state=active --no-legend 'tower-mt2-*' 2>/dev/null | grep -q .; then
  echo "run_e4pc.sh: a tower-mt2-* unit is active" >&2; exit 3
fi
# GPU idle
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") || exit 1
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
  echo "run_e4pc.sh: GPU$GPU has a compute process" >&2; exit 3
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU") || exit 1
[ "$USED" -lt 1024 ] || { echo "run_e4pc.sh: GPU$GPU has ${USED} MiB in use" >&2; exit 3; }
# The frozen inputs must still verify.
"$PY" - <<EOF || { echo "run_e4pc.sh: frozen window manifest check failed" >&2; exit 4; }
import sys; sys.path.insert(0, '$D'); import pc_windows as W
W.read_with_sha('$D/e4pc_windows_train.json')
EOF
cd "$R" || exit 1
mkdir -p "$D/logs" "$D/tmp"
export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$D/tmp"
unset XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_PREALLOCATE JAX_PLATFORMS
DEADLINE=${DEADLINE_UTC:-$(date -u -d '+7 hours 45 minutes' +%Y-%m-%dT%H:%M:%S+00:00)}
ARGS="--seed 42 --steps 7500 --batch-size 8 --peak-lr 5e-6 --warmup-steps 100 --phase-input events --init-params $G42 --place-loss-weight 3 --pc-anchor obs --deadline-utc $DEADLINE"
if [ "$MODE" = preflight ]; then
  ARGS="$ARGS --eval-every 3 --checkpoints final"
  ARGS=$(echo "$ARGS" | sed 's/--steps 7500/--steps 3/')
  nohup sh -c "timeout 3600 taskset -c $CPUS $PY -u $D/train_e4pc.py --name $NAME $ARGS && timeout 1800 $PY -u $D/check_preflight_e4pc.py $NAME" \
    >> "$D/logs/$NAME.log" 2>&1 &
else
  ARGS="$ARGS --eval-every 500"
  nohup timeout 28800 taskset -c "$CPUS" "$PY" -u "$D/train_e4pc.py" --name "$NAME" $ARGS >> "$D/logs/$NAME.log" 2>&1 &
fi
echo "run_e4pc.sh: started $MODE $NAME on GPU$GPU pid $! (log $D/logs/$NAME.log)"
