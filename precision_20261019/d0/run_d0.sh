#!/usr/bin/env bash
# D0 image-swap gain: runner (Aliyun). All GPU work goes through gpu_job() below.
#
#   run_d0.sh labels                                   CPU: build labels/d0_labels_v1.* (train+validation only)
#   run_d0.sh swap RUN [CHECKPOINT] [d0_swap.py args]  GPU: one model/checkpoint -> dumps/<tag>.npz (foreground)
#   run_d0.sh analyze DUMP.npz [DUMP.npz ...] [-- d0_analyze.py args]   CPU: FK, g, bootstrap -> results/
#   run_d0.sh default                                  E1, E3, G42-final swaps, then the joint analysis (background)
#   run_d0.sh pending                                  E5 zero1 cross-check + E4 swap, then the joint analysis (background)
#
# GPU policy (precision_20261019 rules as of 2026-10-19 18:15 UTC): GPU4 only, and only once the main session has
# created /nvme4/tower-challenge-training/evaluation/precision_20261019/GPU4_OPEN; every job holds
# .../precision_20261019/gpu4.lock, runs with JAX preallocation off and a 0.25 memory fraction, and refuses to start
# unless GPU4 has >= 25 GiB free once the lock is held. GPU5 (official endpoint), GPU6/7 (production) and GPU2 (shared
# with another project) are always refused. GPU0/1/3 are refused unless the main session sets
# D0_ALLOW_GPU0_3=yes-main-session after MT v2 has released them, and even then only when that GPU has no compute process.
set -euo pipefail
B=/nvme4/tower-challenge-training
P=$B/evaluation/precision_20261019
D=$P/d0
OPENPI_PY=$B/comparison/vendor/openpi/.venv/bin/python
SIM_PY=$B/evaluation/simulation/.venv/bin/python
GPU=${D0_GPU:-4}
LOCK=$P/gpu$GPU.lock
JOB_TIMEOUT=${D0_JOB_TIMEOUT:-3600}
LOCK_WAIT=${D0_LOCK_WAIT:-10800}
mkdir -p "$D/logs" "$D/dumps" "$D/results" "$D/labels" "$D/scratch"

gpu_free_mib() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g="$1" '$1==g{print $2}'; }
gpu_busy() {  # number of compute processes on GPU index $1
  local uuid
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$1" '$1==g{print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid" || true
}

check_gpu() {
  local free
  case "$GPU" in
    4) if [ ! -e "$P/GPU4_OPEN" ]; then
         echo "REFUSED: $P/GPU4_OPEN does not exist (the main session creates it after the MT v2 GPU preflight)" >&2; return 3; fi ;;
    0|1|3)
       # GPU0-3 belong to MT v2 until the main session releases them; an idle moment between MT v2 jobs is not a release.
       if [ "${D0_ALLOW_GPU0_3:-}" != "yes-main-session" ]; then
         echo "REFUSED: GPU$GPU is reserved for MT v2; only the main session may set D0_ALLOW_GPU0_3=yes-main-session after it frees GPU0-3" >&2; return 3; fi
       if [ "$(gpu_busy "$GPU")" != "0" ]; then echo "REFUSED: GPU$GPU has compute processes (MT v2 or other)" >&2; return 3; fi ;;
    *) echo "REFUSED: GPU$GPU is not allowed for D0 (2: other project, 5: official endpoint, 6/7: production endpoints)" >&2; return 3 ;;
  esac
  free=$(gpu_free_mib "$GPU")
  if [ -z "$free" ] || [ "$free" -lt 25600 ]; then echo "REFUSED: GPU$GPU free ${free:-?} MiB < 25 GiB" >&2; return 3; fi
}

gpu_job() {  # gpu_job LOGNAME CMD... ; runs CMD under the lock with the memory policy
  local log=$D/logs/$1.log; shift
  export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
         XLA_FLAGS=--xla_gpu_enable_triton_gemm=false D0_GPU=$GPU
  # refuse early (sentinel, GPU index, free memory) instead of queueing on the lock
  if ! check_gpu >> "$log" 2>&1; then tail -1 "$log" >&2; return 3; fi
  echo "$(date -u +%FT%TZ) waiting for $LOCK (GPU$GPU)" >> "$log"
  flock -w "$LOCK_WAIT" "$LOCK" bash -c '
    set -e
    D0_LIB_ONLY=1 source "$0"
    check_gpu
    echo "$(date -u +%FT%TZ) lock held; GPU$GPU free $(gpu_free_mib $GPU) MiB; start: $*"
    t0=$(date +%s)
    timeout '"$JOB_TIMEOUT"' "$@"
    echo "$(date -u +%FT%TZ) done in $(( $(date +%s) - t0 )) s"
  ' "$D/run_d0.sh" "$@" >> "$log" 2>&1
}

# When sourced by gpu_job's inner shell, only define the functions.
if [ "${D0_LIB_ONLY:-0}" = 1 ]; then return 0; fi
if [ $# -lt 1 ]; then sed -n 2,16p "$0"; exit 0; fi

E1=pi05v3_G_events_s42_cont7500_lr5e6_20261015
E3=pi05v5_G_events_sf_s42_cont7500_lr5e6_20261015
G42=pi05v3_G_events_s42_20261014
E4=pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017
E5DUMP=$P/e5/offline/e5_dump_${E1}__final.npz
cd "$D"
case "$1" in
  labels)
    timeout 1800 "$SIM_PY" -I d0_labels.py "${@:2}" 2>&1 | tee -a logs/labels.log ;;
  swap)
    if [ $# -lt 3 ]; then echo "usage: run_d0.sh swap RUN CHECKPOINT [d0_swap.py args]" >&2; exit 2; fi
    RUN=$2; CK=$3; shift 3
    TAG=$(basename "$RUN")__$CK
    prev=""; for a in "$@"; do [ "$prev" = "--tag" ] && TAG=$a; prev=$a; done
    rc=0; gpu_job "swap_$TAG" "$OPENPI_PY" d0_swap.py --run "$RUN" --checkpoint "$CK" "$@" || rc=$?
    tail -4 "logs/swap_$TAG.log"; exit $rc ;;
  analyze)
    shift; DUMPS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do DUMPS+=("$1"); shift; done; [ "${1:-}" = "--" ] && shift
    timeout 1800 "$SIM_PY" -I d0_analyze.py --dumps "${DUMPS[@]}" "$@" 2>&1 | tee -a logs/analyze.log ;;
  default)
    nohup bash -c "
      cd '$D'
      for spec in $E1:final $E3:final $G42:final; do
        ./run_d0.sh swap \"\${spec%%:*}\" \"\${spec##*:}\" --variants all,back_wrist,left_wrist,left_back --parity || echo \"SWAP_FAILED \$spec\"
      done
      ./run_d0.sh analyze dumps/${E1}__final.npz dumps/${E3}__final.npz dumps/${G42}__final.npz \
        -- --reference ${E1}__final --out results/d0_E1_E3_G42
    " > logs/default.log 2>&1 &
    echo "started default chain, pid $!, log $D/logs/default.log" ;;
  pending)
    # 1) zero1 cross-check against the E5 component's B=1 zero1 dump (140 validation windows) + a 64-job smoke;
    # 2) E4 (place-loss) full swap; 3) joint analysis of E1, E3, G42-final and E4 with the cross-check listed.
    nohup bash -c "
      cd '$D'
      ./run_d0.sh swap $E1 final --sets validation --limit 64 --e5-check $E5DUMP --tag e5check_E1 --out-dir scratch --no-hash-params \
        || echo E5CHECK_FAILED
      ./run_d0.sh swap $E4 final --variants all,back_wrist,left_wrist,left_back --parity || echo SWAP_FAILED_E4
      X=''; [ -f scratch/e5check_E1.json ] && X='--cross-check-json scratch/e5check_E1.json'
      D4=''; N=d0_E1_E3_G42_x; [ -f dumps/${E4}__final.npz ] && D4=dumps/${E4}__final.npz && N=d0_E1_E3_G42_E4
      ./run_d0.sh analyze dumps/${E1}__final.npz dumps/${E3}__final.npz dumps/${G42}__final.npz \$D4 \
        -- --reference ${E1}__final --out results/\$N \$X
      echo D0_PENDING_DONE
    " > logs/pending.log 2>&1 &
    echo "started pending chain, pid $!, log $D/logs/pending.log" ;;
  *) echo "unknown command $1" >&2; exit 2 ;;
esac
