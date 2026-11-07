#!/bin/bash
# [v7t4 pulse] Aliyun, CPU only, nice 10. Gate of the trained T4 candidate: static (only weights, train info, schedule and the VERSION line differ from v2), input audit, rows through the unchanged filter (kin, replay), limits checked independently, determinism (two runs byte-identical), protocol through the unchanged shim (own unit tower-raxam-v7p-test, port 9879, both variants, stopped after). Logs train/gate_<NAME>/run.log, last line GATE_END. Local replica tooling, nothing official.
# usage: cpu_gate_v7p.sh BUNDLE_NAME [noshim]
set -u
T=/nvme4/tower-challenge-training
R=$T/rax_am_20261029
D=$R/v7/pulse/train
cd $D || exit 1
PY=$T/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
N=$1
B=$D/bundles/$N
V2=$R/v4/bundles/rax-am-t4-v2
A=$R/v4/tests
G=gate_$N; rm -rf $G; mkdir -p $G/rows $G/again
L=$G/run.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
(cd $B && sed 's/\r$//' ../$N.sha256 | sha256sum -c --quiet) && log "PASS sha list" || log "FAIL sha list"
sha256sum bundles/$N.sha256 >> $L
sed "s/^res\['weights'\] = /expected = [f for f in expected if f.endswith('.py')]\nres['weights'] = /" $A/test_bundle_static_v4.py > $G/test_static.py
CH=""
for V in task4-2_full_tower_pushdown_2 task4-3_full_tower_pushdown_3; do for f in executor.npz selector.npz train_info.json fixed_schedule.json; do CH="$CH models/$V/$f"; done; done
nice -n 10 $PY -I -B $G/test_static.py $B $V2 $G/static.json policy_t4am.py $CH > $G/static.log 2>&1 && log "PASS static" || log "FAIL static (see static.log; weights are expected to change, the list in static.json is what counts)"
V42=task4-2_full_tower_pushdown_2; V43=task4-3_full_tower_pushdown_3
E42="episode_000081_20260914T072543Z_6b366e3a episode_000080_20260914T072543Z_646f4465"
E43="episode_000025_20260914T074229Z_6c349345 episode_000024_20260914T074229Z_6b9a1e9a"
nice -n 10 $PY -B $A/audit_inputs_t4am.py $B $V42 episode_000080_20260914T072543Z_646f4465 $G/audit_42.json > $G/audit_42.log 2>&1 && log "PASS audit 4-2" || log "FAIL audit 4-2" &
nice -n 10 $PY -B $A/audit_inputs_t4am.py $B $V43 episode_000024_20260914T074229Z_6b9a1e9a $G/audit_43.json > $G/audit_43.log 2>&1 && log "PASS audit 4-3" || log "FAIL audit 4-3" &
wait
one() { # VAR TAG EP MODE
  nice -n 10 $PY -B $A/run_rows_t4.py $B $1 $3 $4 $G/rows/new_$2_$4_$3.npz > $G/rows/new_$2_$4_$3.log 2>&1
  nice -n 10 $PY -B $A/run_rows_t4.py $B $1 $3 $4 $G/again/new_$2_$4_$3.npz > $G/again/new_$2_$4_$3.log 2>&1
  $PY -I -B $R/v6/t4iter/tests/cmp_rows.py $G/rows/new_$2_$4_$3.npz $G/again/new_$2_$4_$3.npz identical >> $G/cmp_determinism.log 2>&1 && log "PASS determinism $2 $4 $3" || log "FAIL determinism $2 $4 $3"
}
for M in kin replay; do
  for E in $E42; do one $V42 42 $E $M & done
  for E in $E43; do one $V43 43 $E $M & done
  wait
done
$PY -I -B $A/check_rows_limits.py $G/rows $R/v4/bundles > $G/limits_rows.log 2>&1 && log "PASS limits (rows)" || log "FAIL limits (rows)"
if [ "${2:-}" != noshim ]; then
TR=$T/rax_policy_20261024/ref/official
mkdir -p shim; cp -f $R/v4/shim/serve_t4am.py shim/serve_t4am.py
cmp $R/v4/shim/serve_t4am.py shim/serve_t4am.py || log "FAIL shim copy"
for v in 4-2 4-3; do
  case $v in 4-2) VAR=$V42; EP=episode_000080_20260914T072543Z_646f4465 ;; 4-3) VAR=$V43; EP=episode_000024_20260914T074229Z_6b9a1e9a ;; esac
  TRACK=$TR/official_track_task${v}_30hz.json; rm -f shim/serve/raxam-v7p-test-${v}_manifest.json
  systemd-run --unit=tower-raxam-v7p-test --collect --property=Restart=no --property=Nice=10 --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=4 --property=WorkingDirectory=$D \
    $PY -I -B $D/shim/serve_t4am.py --key raxam-v7p-test-$v --policy-id task$v-rax-am-v7p --port 9879 --bundle $B --track $TRACK --track-sha $(sha256sum $TRACK | cut -c1-64) --selector-mode learned >> $L 2>&1
  for i in $(seq 1 90); do (exec 3<>/dev/tcp/127.0.0.1/9879) 2>/dev/null && break; sleep 1; done
  nice -n 10 $PY -B $A/test_shim_t4am.py 9879 task$v-rax-am-v7p $B $TRACK $VAR $EP $G/shim_$v.json > $G/shim_$v.log 2>&1 && log "PASS shim $v" || log "FAIL shim $v"
  systemctl stop tower-raxam-v7p-test
  sleep 2
done
fi
log "GATE_END"
