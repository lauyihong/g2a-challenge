#!/bin/sh
# run_serve_mt2.sh -- launcher of serve_mt2.py (MT v2 multi-task pi0.5 with mt_phase counters, camfix, inference mode).
# Localhost only (serve_mt2.py binds 127.0.0.1); never routed through the public gateway by this script.
# usage: run_serve_mt2.sh GPU KEY RUN CK PID PORT MEM MODE [TRACK]
#   GPU    7 (headroom next to the production services, never touched) or 0|1|2|3 (only when idle)
#   KEY    name of serve/KEY_manifest.json, serve/KEY.log, serve/obslog/KEY.jsonl next to serve_mt2.py
#   RUN    run name under comparison_mt/runs (train_mt_v2.py --phase-input events), e.g. pi05mt2_t123_events_s42_stage1_20261019
#   CK     best | final
#   PID    policy id reported in the greeting
#   PORT   127.0.0.1 port
#   MEM    XLA_PYTHON_CLIENT_MEM_FRACTION (GPU7: <= 0.30; the server is started with XLA_PYTHON_CLIENT_PREALLOCATE=false)
#   MODE   mean8 | sample10
#   TRACK  optional track.json (default: official Task3-2 10 Hz track closed_loop_20261012/task3-2_track_10hz.json)
# Guards (refuse to start: exit 3; bad arguments: exit 2):
#   GPU4/5/6 always; GPU7: MEM <= 0.30 and free >= max(35840 MiB, MEM x total + 1 GiB); GPU0-3: no compute process
#   and < 1 GiB used; PORT already listening; lock busy.
# Lock: EXCLUSIVE non-blocking flock held by the server process for its whole life (fd 9 is inherited through exec,
#   so this script's PID becomes the server's PID; kill -TERM that PID to stop it and release the lock):
#   GPU7 -> ${MT2_GPU7_LOCK:-evaluation/precision_20261019/gpu7.lock} (must exist); MT2_GPU7_LOCK=none only when the
#           caller already holds the lock and the server inherits it (run_tests_gpu7.sh holds gpu7b.lock);
#   GPU0-3 -> deployment/task_mt2_20261020/locks/gpu<N>.lock (created here).
# MT2_DRY_RUN=1: run every check (and probe the lock), print the command, start nothing.
set -u
[ $# -eq 8 ] || [ $# -eq 9 ] || { echo "usage: $0 GPU KEY RUN CK PID PORT MEM MODE [TRACK]" >&2; exit 2; }
GPU=$1; KEY=$2; RUN=$3; CK=$4; PID=$5; PORT=$6; MEM=$7; MODE=$8
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt2_20261020
TRACK=${9:-$B/closed_loop_20261012/task3-2_track_10hz.json}
case "$MODE" in mean8|sample10) ;; *) echo "REFUSED bad mode $MODE" >&2; exit 2;; esac
case "$CK" in best|final) ;; *) echo "REFUSED bad checkpoint $CK" >&2; exit 2;; esac
case "$PORT" in ''|*[!0-9]*) echo "REFUSED bad port $PORT" >&2; exit 2;; esac
case "$KEY" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad key $KEY" >&2; exit 2;; esac
case "$PID" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad policy id $PID" >&2; exit 2;; esac
case "$RUN" in ''|*[!A-Za-z0-9._-]*) echo "REFUSED bad run name $RUN" >&2; exit 2;; esac
case "$MEM" in ''|*[!0-9.]*) echo "REFUSED bad MEM $MEM" >&2; exit 2;; esac
awk -v m="$MEM" 'BEGIN{exit !(m > 0 && m <= 0.9)}' || { echo "REFUSED MEM $MEM outside (0, 0.9]" >&2; exit 2; }
[ -d "$B/comparison_mt/runs/$RUN" ] || { echo "REFUSED no run $RUN" >&2; exit 2; }
[ -f "$TRACK" ] || { echo "REFUSED no track $TRACK" >&2; exit 2; }
_q(){ nvidia-smi "$@" --format=csv,noheader,nounits; }
case "$GPU" in
  7) awk -v m="$MEM" 'BEGIN{exit !(m <= 0.30)}' || { echo "REFUSED GPU7: MEM $MEM > 0.30" >&2; exit 3; }
     LOCK=${MT2_GPU7_LOCK:-$B/evaluation/precision_20261019/gpu7.lock}
     [ "$LOCK" = none ] || [ -e "$LOCK" ] || { echo "REFUSED GPU7: lock file $LOCK does not exist (not created here)" >&2; exit 3; }
     TOTAL=$(_q --query-gpu=memory.total -i 7) || { echo "REFUSED nvidia-smi failed" >&2; exit 3; }
     FREE=$(_q --query-gpu=memory.free -i 7) || { echo "REFUSED nvidia-smi failed" >&2; exit 3; }
     NEED=$(awk -v m="$MEM" -v t="$TOTAL" 'BEGIN{n = int(m * t) + 1024; if (n < 35840) n = 35840; printf "%d", n}')
     [ "$FREE" -ge "$NEED" ] || { echo "REFUSED GPU7: $FREE MiB free, needs $NEED MiB" >&2; exit 3; };;
  0|1|2|3)
     UUID=$(_q --query-gpu=uuid -i "$GPU") || { echo "REFUSED nvidia-smi failed" >&2; exit 3; }
     USED=$(_q --query-gpu=memory.used -i "$GPU") || { echo "REFUSED nvidia-smi failed" >&2; exit 3; }
     NB=$(_q --query-compute-apps=gpu_uuid | grep -c "$UUID")
     [ "$NB" = 0 ] && [ "$USED" -lt 1024 ] || { echo "REFUSED GPU$GPU: busy ($NB compute processes, $USED MiB used)" >&2; exit 3; }
     mkdir -p "$D/locks"; LOCK=$D/locks/gpu$GPU.lock; [ -e "$LOCK" ] || : > "$LOCK";;
  *) echo "REFUSED GPU$GPU: only 7 (headroom) or an idle 0-3" >&2; exit 3;;
esac
if ss -ltn | grep -q "[:.]$PORT "; then echo "REFUSED port $PORT already listening" >&2; exit 3; fi
[ "$LOCK" = none ] || flock -n "$LOCK" true || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
PY=$B/comparison/vendor/openpi/.venv/bin/python
CMD="$PY -u $D/serve_mt2.py --key $KEY --policy-id $PID --port $PORT --run $RUN --checkpoint $CK --inference-mode $MODE --track $TRACK"
if [ "${MT2_DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN_OK GPU=$GPU MEM=$MEM lock=$LOCK cmd: $CMD"; exit 0; fi
cd "$B" || exit 1
umask 077
mkdir -p "$D/serve" "$D/tmp"
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
unset JAX_COMPILATION_CACHE_DIR MT2_CPU_TEST
if [ "$LOCK" != none ]; then
  exec 9<"$LOCK" || { echo "REFUSED cannot open $LOCK" >&2; exit 3; }
  flock -n 9 || { echo "REFUSED lock busy: $LOCK" >&2; exit 3; }
fi
echo "LAUNCH $(date -u +%FT%TZ) pid=$$ GPU=$GPU MEM=$MEM lock=$LOCK mode=$MODE port=$PORT run=$RUN ck=$CK" >> "$D/serve/$KEY.log"
exec $CMD >> "$D/serve/$KEY.log" 2>&1
