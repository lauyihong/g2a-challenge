#!/bin/sh
# run_mt3_gpu4.sh -- 2026-10-24 GPU4 re-host launcher for the two MT3 official candidates (user: all four official
# candidates on one card, GPU4). Copy-and-adapt of deployment/task_mt2_20261020/run_serve_mt3_30hz_v2.sh (not edited):
# same server file, same arguments, same environment, same key lock; differences: GPU4 instead of GPU0, the GPU guard is
# gpu4_mt3_wrap.py (lcs / i30 / mt3 official servers may share the card), slot locks gpu4_mt3i30_slot{1,2}.lock,
# MEM default .22 (so that 2 x .25 + 2 x .22 < 1 of the card).
# usage: run_mt3_gpu4.sh a|a2 [MEM]
set -u
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt2_20261020
W=$B/deployment/gpu4_rehost_20261024
SERVER=$D/serve_mt3_30hz_v2.py
TRACK=$B/deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json
case "${1:-}" in
  a)  KEY=pi05-mt3ai30;  RUN=pi05mt3a_t123_events_offsets_s42_20261022;  ID=task123-pi05-MT3a-final-mean8-camfix-interp30-v1;  PORT=9267;;
  a2) KEY=pi05-mt3a2i30; RUN=pi05mt3a2_t123_events_offsets_s42_20261023; ID=task123-pi05-MT3a2-final-mean8-camfix-interp30-v1; PORT=9268;;
  *) echo "usage: $0 a|a2 [MEM]" >&2; exit 2;;
esac
MEM=${2:-.22}
awk -v m="$MEM" 'BEGIN{exit !(m > 0 && m <= 0.25)}' || { echo "REFUSED MEM $MEM outside (0, 0.25]" >&2; exit 2; }
[ "$(sha256sum "$TRACK" | cut -d' ' -f1)" = 3bb8d1b78ffd4849161cd1dccbc1b6f45188ea0e8ebcbec9d4a1d1ba41e81357 ] || { echo "REFUSED track sha" >&2; exit 2; }
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening" >&2; exit 3; fi
PY=$B/comparison/vendor/openpi/.venv/bin/python
cd "$B" || exit 1
umask 077
mkdir -p "$D/serve" "$D/tmp" "$D/locks"
export CUDA_VISIBLE_DEVICES=4 CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
unset JAX_COMPILATION_CACHE_DIR MT2_CPU_TEST
KLOCK=$D/locks/i30_key_$KEY.lock; [ -e "$KLOCK" ] || : > "$KLOCK"
exec 8<"$KLOCK" || { echo "REFUSED cannot open $KLOCK" >&2; exit 3; }
flock -n 8 || { echo "REFUSED key lock busy: $KLOCK" >&2; exit 3; }
LOCK=
for n in 1 2; do
  L=$D/locks/gpu4_mt3i30_slot$n.lock; [ -e "$L" ] || : > "$L"
  exec 9<"$L" || { echo "REFUSED cannot open $L" >&2; exit 3; }
  if flock -n 9; then LOCK=$L; break; fi
  exec 9<&-
done
[ -n "$LOCK" ] || { echo "REFUSED both GPU4 mt3 slot locks are busy" >&2; exit 3; }
echo "LAUNCH $(date -u +%FT%TZ) pid=$$ GPU=4 MEM=$MEM lock=$LOCK key_lock=$KLOCK mode=mean8 schedule=a port=$PORT run=$RUN ck=final server=serve_mt3_30hz_v2.py wrapper=gpu4_mt3_wrap.py" >> "$D/serve/$KEY.log"
exec $PY -u $W/gpu4_mt3_wrap.py $SERVER --key $KEY --policy-id $ID --port $PORT --run $RUN --checkpoint final \
  --inference-mode mean8 --schedule a --track $TRACK >> "$D/serve/$KEY.log" 2>&1
