#!/usr/bin/env bash
# A new offline evaluation only. Never trains, submits, or opens a public port.
set -euo pipefail
ROOT=/nvme4/tower-challenge-training
cd "$ROOT"
CPU="$ROOT/.venv/bin/python"
PI="$ROOT/comparison/vendor/openpi/.venv/bin/python"
if [[ "${1:-}" == "--verify-only" ]]; then
  RESULT="${2:-$ROOT/comparison/full_ft_acceptance/20261012T165517_024248201}"
  exec "$CPU" verify_pi05_full_acceptance.py --results "$RESULT"
fi
if [[ $# -gt 0 ]]; then
  printf 'Usage: bash run_pi05_full_acceptance.sh [--verify-only RESULT_DIR]\n' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.60
export WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
STAMP="$(date -u +%Y%m%dT%H%M%S_%N)"
RESULT="$ROOT/comparison/full_ft_acceptance/$STAMP"
"$PI" -u accept_pi05_full.py --output "$RESULT"
mkdir "$RESULT/code"
for file in pi05_full_policy.py accept_pi05_full.py comparison_pi05.py comparison_pi05_full.py comparison_metrics.py overnight_robustness.py report_pi05_full_acceptance.py verify_pi05_full_acceptance.py run_pi05_full_acceptance.sh; do
  cp "$ROOT/$file" "$RESULT/code/$file"
done
cp "$ROOT/comparison/interface/serve_policy.py" "$RESULT/code/serve_policy.py"
"$CPU" report_pi05_full_acceptance.py --results "$RESULT"
"$CPU" verify_pi05_full_acceptance.py --results "$RESULT" | tee "$RESULT/delivery_verification.json"
printf '\nACCEPTANCE_PASSED: %s\n' "$RESULT"
