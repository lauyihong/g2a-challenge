#!/bin/bash
# AUX-src: refusal test of run_aux.sh GPU selection (2026-10-19, GPU policy of 18:15 UTC). Launches nothing:
#  - runs COPIES of run_aux.sh whose interpreter is /bin/echo (so even a wrongly accepted case only prints a command),
#    whose GPU4_OPEN / gpu4.lock / output directory point into tmp/refusal_test (shared flag, lock, logs untouched);
#  - a fake nvidia-smi first on PATH: GPU0 has a compute process, GPU1 has 2000 MiB in use, GPU2/3 idle;
#    GPU4 free memory = $FAKE_GPU4_FREE MiB, GPU4 has a compute process iff FAKE_GPU4_BUSY=1.
# Expected exit codes: train/preflight 2 for GPU4-9, 3 for GPU0 (compute process) and GPU1 (memory in use), 0 for an
# idle GPU3 (the echo copy only prints the command); smoke4/compat4 4 without GPU4_OPEN; smoke4 3 when GPU4 has < 90 GiB
# free or a compute process, 0 when free and idle; compat4 0 with >= 25 GiB free even if busy, 3 below; smoke5/compat5 2.
# Writes results/test_launcher_refusal_<UTC>.txt; exit 1 on any unexpected result.
set -u
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/aux
T=$D/tmp/refusal_test
TS=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$T/bin" "$D/results"
rm -f "$T/GPU4_OPEN_present" "$T/GPU4_OPEN_absent"; touch "$T/GPU4_OPEN_present"
for v in absent present; do
  sed -e "s#^PY=.*#PY=/bin/echo#" -e "s#^OPEN4=.*#OPEN4=$T/GPU4_OPEN_$v#" -e "s#^LOCK4=.*#LOCK4=$T/gpu4.lock#" \
      -e "s#^D=.*#D=$T/D#" "$D/run_aux.sh" > "$T/run_aux_echo_$v.sh"
  chmod +x "$T/run_aux_echo_$v.sh"
  grep -q '^PY=/bin/echo$' "$T/run_aux_echo_$v.sh" && grep -q "^OPEN4=$T/" "$T/run_aux_echo_$v.sh" \
    && grep -q "^LOCK4=$T/" "$T/run_aux_echo_$v.sh" && grep -q "^D=$T/D$" "$T/run_aux_echo_$v.sh" \
    || { echo "copy $v not rewritten" >&2; exit 1; }
done
cat > "$T/bin/nvidia-smi" <<'EOF'
#!/bin/bash
args="$*"; idx=$(echo "$args" | sed -n 's/.*-i \([0-9]\).*/\1/p')
case "$args" in
  *query-gpu=uuid*) echo "GPU-fake-$idx" ;;
  *query-compute-apps*) echo "GPU-fake-0"; [ "${FAKE_GPU4_BUSY:-0}" = 1 ] && echo "GPU-fake-4"; true ;;
  *query-gpu=memory.used*) if [ "$idx" = 1 ]; then echo 2000; else echo 0; fi ;;
  *query-gpu=memory.free*) if [ "$idx" = 4 ]; then echo "${FAKE_GPU4_FREE:-97000}"; else echo 97000; fi ;;
  *) echo "unexpected nvidia-smi $args" >&2; exit 9 ;;
esac
EOF
chmod +x "$T/bin/nvidia-smi"
out=$D/results/test_launcher_refusal_$TS.txt
: > "$out"
fail=0
run_case() {   # expected_exit copy(absent|present) cmd args...   (env FAKE_* set by the caller)
  local want=$1 v=$2; shift 2
  local got msg
  msg=$(PATH=$T/bin:$PATH "$T/run_aux_echo_$v.sh" "$@" 2>&1); got=$?
  local ok=PASS; [ "$got" = "$want" ] || { ok=FAIL; fail=1; }
  echo "$ok [$v: $* | free4=${FAKE_GPU4_FREE:-97000} busy4=${FAKE_GPU4_BUSY:-0}] expected exit $want got $got :: $(echo "$msg" | grep -v '^log ' | head -1 | cut -c1-170)" | tee -a "$out"
}
for g in 4 5 6 7 9; do run_case 2 present train $g refusal_test_name; run_case 2 present preflight $g; done
run_case 3 present train 0 refusal_test_name
run_case 3 present preflight 0
run_case 3 present train 1 refusal_test_name
run_case 3 present preflight 1
run_case 0 present train 3 refusal_test_name   # idle card accepted: the echo copy prints the training command
run_case 4 absent smoke4
run_case 4 absent compat4 /nonexistent/run final
run_case 0 present smoke4
FAKE_GPU4_FREE=50000 run_case 3 present smoke4
FAKE_GPU4_BUSY=1 run_case 3 present smoke4
FAKE_GPU4_FREE=30000 FAKE_GPU4_BUSY=1 run_case 0 present compat4 /nonexistent/run final
FAKE_GPU4_FREE=20000 run_case 3 present compat4 /nonexistent/run final
run_case 2 present smoke5
run_case 2 present compat5 /nonexistent/run
sleep 1
rm -rf "$T/D"   # logs / lock files written by the echo copies (their output directory)
echo "sha256 run_aux.sh $(sha256sum "$D/run_aux.sh" | cut -c1-64)" >> "$out"
[ $fail = 0 ] && echo "ALL PASS" | tee -a "$out" || echo "SOME FAILED" | tee -a "$out"
exit $fail
