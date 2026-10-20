#!/bin/bash
# AUX-src launcher (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md rank 3). Run from anywhere; everything is written
# under evaluation/precision_20261019/aux/ (logs/, results/, runs/, scratch/, jax-cache/, tmp/).
#
#   run_aux.sh cpu-tests [numeric|model|trainer ...]   CPU tests (each group its own process, JAX_PLATFORMS=cpu)
#   run_aux.sh smoke4                                  GPU4 real-model smoke (smoke_gpu4.py: beta 0 bit-identity vs E1,
#                                                      beta auto 4 steps + checkpoint, serve_v4/serve_v6 compat)
#   run_aux.sh compat4 RUN_DIR [best|final] [--reference-run NAME]
#                                                      serve_v4 / serve_v6 loader check of a run's checkpoint, GPU4
#   run_aux.sh gate RUN_DIR [--recompute] [--step N]   step-2500 gate (file check on CPU; --recompute = GPU4 forward)
#   run_aux.sh preflight GPU                           30 full steps on a FREE GPU0-3 card (memory / speed), no save
#   run_aux.sh train GPU [NAME] [extra train_aux.py arguments]
#                                                      the real run on a FREE GPU0-3 card, E1's recipe + AUX-src,
#                                                      started detached (nohup + timeout); prints the log path
# GPU rules (policy of 2026-10-19 18:15 UTC): GPU5 is an official evaluation endpoint and is never used (gpu5.lock is not
# touched). Smoke / compat / gate --recompute run on GPU4 only, only while evaluation/precision_20261019/GPU4_OPEN
# exists, holding evaluation/precision_20261019/gpu4.lock (one GPU4 job at a time across components), with
# CUDA_VISIBLE_DEVICES=4, no preallocation, triton gemm off, memory fraction 0.25 (0.9 only for the training smoke, which
# also requires GPU4 to have no compute process and >= 90 GiB free; the 0.25 jobs require >= 25 GiB free).
# train / preflight: GPU0-3 only and only when the card has no compute process and < 1 GiB in use (the main session
# launches them when MT v2 frees a card); GPU4-7 refused.
set -euo pipefail
B=/nvme4/tower-challenge-training
P=$B/evaluation/precision_20261019
D=$P/aux
PY=$B/comparison/vendor/openpi/.venv/bin/python
LOCK4=$P/gpu4.lock
OPEN4=$P/GPU4_OPEN
E1=pi05v3_G_events_s42_cont7500_lr5e6_20261015
G42_15000=$B/comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params
TS=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$D/logs" "$D/results" "$D/tmp" "$D/scratch"
cd "$B"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR=$D/tmp

on_gpu4() {   # on_gpu4 FRACTION MIN_FREE_MIB EXCLUSIVE(0|1) TIMEOUT_S cmd...
  local frac=$1 minfree=$2 excl=$3 t=$4; shift 4
  if [ ! -e "$OPEN4" ]; then echo "$(date -u +%FT%TZ) $OPEN4 does not exist: GPU4 is not open for precision work; refusing" >&2; exit 4; fi
  export CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$frac
  export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  flock "$LOCK4" bash -c '
    open4=$1 minfree=$2 excl=$3 t=$4; shift 4
    [ -e "$open4" ] || { echo "$(date -u +%FT%TZ) GPU4_OPEN disappeared while waiting for the lock; refusing" >&2; exit 4; }
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 4 | tr -d " ")
    if [ "$free" -lt "$minfree" ]; then echo "$(date -u +%FT%TZ) GPU4 has only ${free} MiB free (< ${minfree}); refusing" >&2; exit 3; fi
    if [ "$excl" = 1 ]; then
      uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 4)
      if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; then
        echo "$(date -u +%FT%TZ) GPU4 has a compute process; the training smoke needs the card to itself; refusing" >&2; exit 3; fi
    fi
    echo "$(date -u +%FT%TZ) gpu4.lock held; GPU4 free ${free} MiB; CUDA_VISIBLE_DEVICES=4 PREALLOCATE=false FRACTION=$XLA_PYTHON_CLIENT_MEM_FRACTION" >&2
    exec timeout "$t" "$@"' _ "$OPEN4" "$minfree" "$excl" "$t" "$@"
}

free_train_gpu() {   # $1 = GPU index; only 0-3, only when idle
  local gpu=$1 uuid used
  case "$gpu" in 0|1|2|3) ;; *) echo "AUX-src training uses GPU0-3 only (GPU4 precision smokes, GPU5 official endpoint, GPU6/7 production)" >&2; exit 2 ;; esac
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; then
    echo "GPU$gpu already has a compute process; refusing" >&2; exit 3
  fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  if [ "$used" -ge 1024 ]; then echo "GPU$gpu has ${used} MiB in use; refusing" >&2; exit 3; fi
  export CUDA_VISIBLE_DEVICES=$gpu XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
  unset XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION   # trainer default .90, as E1
}

# E1's recipe (comparison/runs/$E1/config.json); train_aux.py --aux-compare-run asserts these equal E1's.
E1_ARGS=(--seed 42 --steps 7500 --batch-size 8 --peak-lr 5e-6 --warmup-steps 100 --ema 0 --state-mode recorded
         --state-noise 0 --phase-input events --checkpoints best_and_final --transition-weight 1 --pad-end 0
         --pad-stride 5 --eval-every 500 --init-params "$G42_15000" --aux-compare-run "$E1")
# Step-1 action loss vs E1's logged step-1 loss for the beta > 0 (fused) program: the model computes in bfloat16 and the
# loss is ~2.6e-4, so a different compiled program moves it by up to ~1e-3 relative (GPU5 smoke 2026-10-19: forward-only
# 8.8e-7, value_and_grad with a restricted backward 1.4e-3), while a wrong batch moves it by 10%-800% (E1 steps 1/2/50:
# 2.6e-4, 2.2e-3, 2.2e-4). beta == 0 runs E1's own program (split path) and is checked bit-for-bit by smoke4.
# The run aborts only above this tolerance and records bit_identical either way (complete.json step_checks_vs_control).
STEP1_RTOL=${AUX_STEP1_RTOL:-2e-2}

cmd=${1:-}; shift || true
case "$cmd" in
  cpu-tests)
    groups=("$@"); [ ${#groups[@]} -gt 0 ] || groups=(numeric model trainer)
    for g in "${groups[@]}"; do
      log=$D/logs/test_cpu_${g}_$TS.log
      echo "group $g -> $log" >&2
      JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= timeout 7200 "$PY" -B -u "$D/test_aux_cpu.py" "$g" > "$log" 2>&1 \
        && echo "group $g PASSED" >&2 || echo "group $g FAILED (see $log)" >&2
    done ;;
  smoke4)
    log=$D/logs/smoke_gpu4_$TS.log
    echo "log $log" >&2
    on_gpu4 0.9 92160 1 14400 "$PY" -B -u "$D/smoke_gpu4.py" > "$log" 2>&1 ;;
  compat4)
    run=${1:?RUN_DIR}; ck=${2:-final}; shift; [ $# -gt 0 ] && shift
    log=$D/logs/compat_$(basename "$run")_${ck}_$TS.log
    echo "log $log" >&2
    on_gpu4 0.25 25600 0 3600 "$PY" -B -u "$D/check_ckpt_compat.py" --run "$run" --checkpoint "$ck" "$@" > "$log" 2>&1 ;;
  gate)
    run=${1:?RUN_DIR}; shift
    if printf '%s\n' "$@" | grep -qx -- --recompute; then
      on_gpu4 0.25 25600 0 3600 "$PY" -B -u "$D/gate_2500.py" --run "$run" "$@"
    else
      JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PY" -B -u "$D/gate_2500.py" --run "$run" "$@"
    fi ;;
  smoke5|compat5)
    echo "GPU5 is an official evaluation endpoint since 2026-10-19 18:15 UTC; use smoke4 / compat4 (GPU4)" >&2; exit 2 ;;
  preflight)
    gpu=${1:?GPU}
    free_train_gpu "$gpu"
    name=aux_src_preflight_gpu${gpu}_$TS
    log=$D/logs/$name.log
    echo "log $log" >&2
    flock -n "$D/tmp/gpu$gpu.lock" timeout 5400 "$PY" -B -u "$D/train_aux.py" --name "$name" "${E1_ARGS[@]}" \
      --steps 30 --eval-every 10 --aux-compare-ignore steps,eval_every --step1-rtol "$STEP1_RTOL" \
      --aux-prefit-steps 20 --aux-gate-step 99999 --no-save --deadline-utc 2026-10-31T00:00:00+00:00 > "$log" 2>&1 ;;
  train)
    gpu=${1:?GPU}; shift
    free_train_gpu "$gpu"
    name=${1:-aux_src_bauto_s42_g42at15000_cont7500_lr5e6_$(date -u +%Y%m%d)}; [ $# -gt 0 ] && shift
    log=$D/logs/$name.log
    deadline=${AUX_DEADLINE_UTC:-2026-10-26T00:00:00+00:00}
    nohup flock -n "$D/tmp/gpu$gpu.lock" timeout 21600 "$PY" -B -u "$D/train_aux.py" --name "$name" "${E1_ARGS[@]}" \
      --step1-rtol "$STEP1_RTOL" --aux-beta auto --aux-ratio-target 0.35 --deadline-utc "$deadline" "$@" > "$log" 2>&1 &
    echo "started pid $! on GPU$gpu: run $D/runs/$name, log $log" ;;
  *)
    sed -n '2,22p' "$D/run_aux.sh"; exit 2 ;;
esac
