#!/bin/bash
# E3 chain (Spatial Forcing, 2026-10-15). Not started automatically. Start it with
#   systemd-run --unit=tower-e3-sf-chain --collect -p WorkingDirectory=/nvme4/tower-challenge-training \
#       /bin/bash /nvme4/tower-challenge-training/evaluation/pi05_v4_20261015/run_e3_chain.sh [--fetch]
# --fetch first runs fetch_vggt.sh (VGGT-1B weights 5,026,367,224 B, CC BY-NC 4.0, + code; via the server proxy): pass it
# only once the user has approved that download. Without --fetch the chain never downloads anything: if the files are
# missing it waits (until WAIT_UNTIL) for them to appear, i.e. for fetch_vggt.sh to be run separately after that approval.
# Stages (each logs to evaluation/pi05_v4_20261015/logs/; status lines in logs/e3_chain_status.jsonl; no automatic retries):
#   0  prerequisites: VGGT code + verified weights present (else wait); disk estimate; CPU-only smoke test of the real
#      VGGT on 2 frames
#   1  wait until unit tower-e1-g42cont is inactive, E1 wrote complete.json, and GPU6 has no compute process (< 2 GiB used)
#   2  VGGT features for all train+validation frames on GPU6 (resumable; aborts if it could not end by FEATURES_FINISH_BY)
#   3  3-step preflight of comparison_pi05_v5_sf.py on GPU6 (E1 settings + SF) and preflight_sf_v5.py; preflight
#      checkpoints are deleted after a pass. A passed preflight is reused only if the sha256 of the code it vetted
#      (trainer, sf_jax.py, sf_store.py) still equals the files on disk (preflight_sf_v5.py --is-current); otherwise it is
#      redone under a run name carrying the code hash. Not started unless preflight + E3 still fit before DEADLINE.
#   4  E3: comparison_pi05_v5_sf.py on GPU6 = E1's settings + Spatial Forcing, deadline 2026-10-16T08:00:00+00:00, with the
#      tap mode the preflight selected. Not started if the code changed since the preflight, or if now + the E3 budget
#      of that mode (split 3.5 h, separate 4.5 h) is after DEADLINE: a run cut by the deadline would end before its cosine
#      schedule and would not be comparable with E1's 7500 steps.
# Only GPU6 is ever made visible (CUDA_VISIBLE_DEVICES=6); GPUs 0-5 and 7 are never touched. Temp/caches under /nvme4.
set -u
ROOT=/nvme4/tower-challenge-training
cd "$ROOT" || exit 1
V=evaluation/pi05_v4_20261015
LOGS=$V/logs
PY=$ROOT/comparison/vendor/openpi/.venv/bin/python
GPU=6
E1_UNIT=tower-e1-g42cont
E1_NAME=pi05v3_G_events_s42_cont7500_lr5e6_20261015
E1_RUN=comparison/runs/$E1_NAME
INIT=/nvme4/tower-challenge-training/comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params
NAME=pi05v5_G_events_sf_s42_cont7500_lr5e6_20261015
PRE_BASE=pi05v5_sf_preflight3_20261015
DEADLINE=2026-10-16T08:00:00+00:00
# Budgets (s): E3 needs about 3.3 h in split mode (pre-fit, compile, 7500 steps, 16 validations), 50-60 % more per step in
# separate mode; the preflight (model load, feature verification, compiles, 20 pre-fit + 3 steps, restore parity) ~0.5 h.
PREFLIGHT_BUDGET=1800
E3_BUDGET_SPLIT=12600
E3_BUDGET_SEPARATE=16200
FEATURES_FINISH_BY=2026-10-16T04:00:00+00:00   # = DEADLINE - E3_BUDGET_SPLIT - PREFLIGHT_BUDGET
WAIT_UNTIL=2026-10-16T03:00:00+00:00
CODE=$V/third_party/vggt_a288dd0
WEIGHTS=$V/third_party/VGGT-1B_860abec
SF_ARGS="--sf-weight 0.1 --sf-layer 12 --sf-proj-lr 2.5e-5 --sf-proj-warmup 100 --sf-prefit-lr 1e-4 --sf-prefit-warmup 50 --sf-compare-run $E1_NAME"
E1_ARGS="--steps 7500 --peak-lr 5e-6 --warmup-steps 100 --phase-input events --checkpoints best_and_final --init-params $INIT"

mkdir -p "$LOGS" "$V/tmp/torch" "$V/tmp/cache"
export TMPDIR=$ROOT/$V/tmp TORCH_HOME=$ROOT/$V/tmp/torch XDG_CACHE_HOME=$ROOT/$V/tmp/cache
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOGS/e3_chain.log"; }
status(){ printf '{"time": "%s", "stage": "%s", "state": "%s", "detail": "%s"}\n' "$(date -u +%FT%TZ)" "$1" "$2" "${3:-}" >> "$LOGS/e3_chain_status.jsonl"; log "STATUS $1 $2 ${3:-}"; }
fail(){ status "$1" failed "$2"; exit "${3:-1}"; }
ts(){ date -u -d "$1" +%s; }
fits(){ [ $(( $(date -u +%s) + $1 )) -le "$(ts $DEADLINE)" ]; }  # $1 = seconds still needed before DEADLINE
gpu_env(){ env CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_enable_triton_gemm=false "$@"; }
cpu_py(){ env CUDA_VISIBLE_DEVICES= "$PY" -u "$@"; }
preflight_current(){ cpu_py $V/preflight_sf_v5.py --is-current >> "$LOGS/e3_chain.log" 2>&1; }
vggt_ready(){ [ -f "$CODE/vggt/models/aggregator.py" ] && [ -f "$WEIGHTS/VERIFIED.json" ] && [ -f "$WEIGHTS/model.safetensors" ]; }
gpu6_idle(){
  local uuid used apps
  uuid=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader 2>/dev/null) || return 1
  used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | grep -c "$uuid")
  [ "$apps" -eq 0 ] && [ "$used" -lt 2048 ]
}
wait_gpu6(){  # $1 = stage name
  while ! gpu6_idle; do
    [ "$(date -u +%s)" -ge "$(ts $WAIT_UNTIL)" ] && fail "$1" "GPU6 still busy at $WAIT_UNTIL"
    sleep 60
  done
}

status chain started "pid $$ args ${*:-none}"
if [ "${1:-}" = "--fetch" ]; then
  status fetch started "fetch_vggt.sh"
  bash $V/fetch_vggt.sh >> "$LOGS/fetch_vggt.log" 2>&1 || fail fetch "fetch_vggt.sh failed (see fetch_vggt.log)"
  status fetch ok ""
elif [ -n "${1:-}" ]; then
  fail chain "unknown argument $1" 2
fi
# ---------------- 0. prerequisites ----------------
[ -e "comparison/runs/$NAME" ] && fail prerequisites "comparison/runs/$NAME already exists" 2
if ! vggt_ready; then
  status wait_vggt started "VGGT code or verified weights missing; waiting for fetch_vggt.sh, to be run only after the user approves the download"
  while ! vggt_ready; do
    [ "$(date -u +%s)" -ge "$(ts $WAIT_UNTIL)" ] && fail wait_vggt "VGGT code or verified weights still missing at $WAIT_UNTIL" 2
    sleep 60
  done
  status wait_vggt ok "$(tr -d '\n' < "$WEIGHTS/VERIFIED.json" | cut -c1-200 | tr '"' "'")"
fi
[ -e "comparison/runs/$NAME" ] && fail prerequisites "comparison/runs/$NAME already exists" 2
env CUDA_VISIBLE_DEVICES= "$PY" -u $V/sf_vggt_features.py --estimate-only --device cpu >> "$LOGS/e3_vggt_features.log" 2>&1 \
  || fail prerequisites "disk estimate failed (see e3_vggt_features.log)" 5
status prerequisites ok
if [ -f $V/tmp/vggt_cpu_smoke/out/manifest.json ]; then
  status cpu_smoke skipped "already done"
else
  status cpu_smoke started "real VGGT on 2 frames, CPU only"
  rm -rf $V/tmp/vggt_cpu_smoke
  "$PY" - <<'EOF' >> "$LOGS/e3_vggt_cpu_smoke.log" 2>&1 || fail cpu_smoke "could not prepare the smoke input"
import json, pathlib, numpy as np
R = pathlib.Path('/nvme4/tower-challenge-training/comparison')
D = pathlib.Path('/nvme4/tower-challenge-training/evaluation/pi05_v4_20261015/tmp/vggt_cpu_smoke')
p = json.loads((R / 'data_protocol.json').read_text())
e = p['split']['train'][0]
(D / 'prepared' / e).mkdir(parents=True)
np.save(D / 'prepared' / e / 'images.npy', np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')[:2])
(D / 'protocol.json').write_text(json.dumps({'split': {'train': [e], 'validation': [], 'test': []}, 'cameras': p['cameras']}))
print('SMOKE_INPUT', e, flush=True)
EOF
  env CUDA_VISIBLE_DEVICES= nice -n 10 taskset -c 0-47 "$PY" -u $V/sf_vggt_features.py --device cpu --batch 2 --splits train \
    --prepared $V/tmp/vggt_cpu_smoke/prepared --protocol $V/tmp/vggt_cpu_smoke/protocol.json --out $V/tmp/vggt_cpu_smoke/out \
    >> "$LOGS/e3_vggt_cpu_smoke.log" 2>&1 || fail cpu_smoke "real VGGT failed on CPU (see e3_vggt_cpu_smoke.log)"
  status cpu_smoke ok "$(grep FEATURES_COMPLETE "$LOGS/e3_vggt_cpu_smoke.log" | tail -1 | cut -c1-200 | tr '"' "'")"
fi

# ---------------- 1. wait for E1 and an idle GPU6 ----------------
status wait_e1 started "unit $E1_UNIT"
while systemctl is-active --quiet "$E1_UNIT"; do
  [ "$(date -u +%s)" -ge "$(ts $WAIT_UNTIL)" ] && fail wait_e1 "E1 still active at $WAIT_UNTIL"
  sleep 60
done
[ -f "$E1_RUN/complete.json" ] || fail wait_e1 "E1 is not active but wrote no complete.json; E3 needs E1 as its control"
wait_gpu6 wait_e1
status wait_e1 ok "$(tr -d '\n' < "$E1_RUN/complete.json" | cut -c1-200 | tr '"' "'")"

# ---------------- 2. VGGT features on GPU6 ----------------
if [ -f $V/vggt_features/manifest.json ]; then
  status features skipped "manifest.json exists"
else
  wait_gpu6 features
  status features started "GPU$GPU"
  gpu_env "$PY" -u $V/sf_vggt_features.py --device cuda --batch 16 --finish-by $FEATURES_FINISH_BY >> "$LOGS/e3_vggt_features.log" 2>&1
  code=$?
  [ $code -eq 3 ] && fail features "projected end after $FEATURES_FINISH_BY (resumable; rerun the chain to continue)" 3
  [ $code -eq 0 ] || fail features "exit $code (see e3_vggt_features.log)"
  status features ok "$(grep FEATURES_COMPLETE "$LOGS/e3_vggt_features.log" | tail -1 | cut -c1-200 | tr '"' "'")"
fi
"$PY" - <<'EOF' >> "$LOGS/e3_chain.log" 2>&1 || fail features "GPU features disagree with the CPU smoke features"
import json, pathlib, numpy as np
V = pathlib.Path('/nvme4/tower-challenge-training/evaluation/pi05_v4_20261015')
smoke = V / 'tmp/vggt_cpu_smoke/out'
e = json.loads((smoke / 'manifest.json').read_text())['episodes'].popitem()[0]
a = np.load(smoke / f'{e}.npy').astype(np.float32)
b = np.load(V / 'vggt_features' / f'{e}.npy', mmap_mode='r')[:2].astype(np.float32)
cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
print('CPU_VS_GPU_FEATURES', json.dumps({'episode': e, 'mean_cos': float(cos.mean()), 'min_cos': float(cos.min()),
      'rel_l2': float(np.linalg.norm(a - b) / np.linalg.norm(b))}), flush=True)
assert cos.mean() > 0.95, cos.mean()
EOF
status features_crosscheck ok "$(grep CPU_VS_GPU_FEATURES "$LOGS/e3_chain.log" | tail -1 | cut -c1-200 | tr '"' "'")"

# ---------------- 3. preflight on GPU6 ----------------
if preflight_current; then
  status preflight skipped "preflight_sf_v5.json passed for the code on disk (sha256 checked)"
else
  CODE_HASH=$(sha256sum comparison_pi05_v5_sf.py $V/sf_jax.py $V/sf_store.py | cut -d' ' -f1 | sha256sum | cut -c1-8)
  PRE=${PRE_BASE}_$CODE_HASH
  [ -e "comparison/runs/$PRE" ] && fail preflight "comparison/runs/$PRE exists from an earlier attempt with this code; inspect and remove it by hand"
  wait_gpu6 preflight
  fits $((PREFLIGHT_BUDGET + E3_BUDGET_SPLIT)) \
    || fail preflight "now + $PREFLIGHT_BUDGET s preflight + $E3_BUDGET_SPLIT s E3 is after $DEADLINE: E3 would be cut before its schedule ends" 4
  status preflight started "3 steps, run $PRE"
  gpu_env "$PY" -u comparison_pi05_v5_sf.py --name $PRE $E1_ARGS --steps 3 --eval-every 3 $SF_ARGS --sf-prefit-steps 20 \
    --sf-compare-ignore steps,eval_every --deadline-utc $DEADLINE >> "$LOGS/$PRE.log" 2>&1 || fail preflight "trainer exit $? (see $PRE.log)"
  gpu_env "$PY" -u $V/preflight_sf_v5.py $PRE >> "$LOGS/preflight_sf_v5.log" 2>&1 || fail preflight "checks failed (see preflight_sf_v5.json)"
  rm -rf "comparison/runs/$PRE/checkpoints"
  status preflight ok "passed; preflight checkpoints removed"
fi

# ---------------- 4. E3 on GPU6 ----------------
wait_gpu6 e3
preflight_current || fail e3 "the code differs from what the passed preflight vetted (see e3_chain.log); rerun the chain" 4
TAP=$(cpu_py $V/preflight_sf_v5.py --tap-mode 2>> "$LOGS/e3_chain.log") || fail e3 "no tap mode in preflight_sf_v5.json" 4
case "$TAP" in
  split) E3_BUDGET=$E3_BUDGET_SPLIT ;;
  separate) E3_BUDGET=$E3_BUDGET_SEPARATE ;;
  *) fail e3 "unexpected tap mode '$TAP'" 4 ;;
esac
fits $E3_BUDGET || fail e3 "now + $E3_BUDGET s ($TAP mode) is after $DEADLINE: E3 would be cut before its schedule ends; not started" 4
status e3 started "$NAME tap $TAP budget ${E3_BUDGET}s"
gpu_env "$PY" -u comparison_pi05_v5_sf.py --name $NAME $E1_ARGS --eval-every 500 $SF_ARGS --sf-tap $TAP --sf-prefit-steps 1000 \
  --deadline-utc $DEADLINE >> "$LOGS/$NAME.log" 2>&1
code=$?
summary=$(tr -d '\n' < "comparison/runs/$NAME/complete.json" 2>/dev/null | cut -c1-300 | tr '"' "'")
[ $code -eq 0 ] || fail e3 "trainer exit $code (see $NAME.log) $summary"
status e3 ok "$summary"
status chain done ""
