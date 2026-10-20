#!/usr/bin/env bash
# All CPU tests of the multi-task v2 trainer (no GPU is touched: JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES= everywhere).
# Lane 1: test_mt_phase (b), test_v2_data (a, c, d), test_v2_model (e).  Lane 2: test_v2_loop.sh (end to end).
# Logs: evaluation/mt_v2_20261019/logs/; results: evaluation/mt_v2_20261019/results/; status: logs/cpu_tests_status.txt
set -u
cd /nvme4/tower-challenge-training
PY=comparison/vendor/openpi/.venv/bin/python
V2=evaluation/mt_v2_20261019
ST=$V2/logs/cpu_tests_status.txt
: > "$ST"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
NICE="nice -n 19 taskset -c 0-47,96-143"
lane1() {
  $NICE $PY -B $V2/test_mt_phase.py > $V2/logs/test_mt_phase.log 2>&1; echo "test_mt_phase exit=$?" >> "$ST"
  $NICE $PY -B $V2/test_v2_data.py 300 > $V2/logs/test_v2_data.log 2>&1; echo "test_v2_data exit=$?" >> "$ST"
  $NICE $PY -B $V2/test_v2_model.py > $V2/logs/test_v2_model.log 2>&1; echo "test_v2_model exit=$?" >> "$ST"

  for r in 1 2; do $NICE $PY -B $V2/determinism_probe.py bfloat16 > $V2/logs/determinism_probe_run$r.log 2>&1; done
  diff <(grep -E "^(HOST|INIT|FWD|STEP1|ACCUM)" $V2/logs/determinism_probe_run1.log) <(grep -E "^(HOST|INIT|FWD|STEP1|ACCUM)" $V2/logs/determinism_probe_run2.log) > $V2/logs/determinism_probe_diff.txt && [ $(grep -cE "^(STEP1|ACCUM_GRADS)" $V2/logs/determinism_probe_run1.log) -eq 2 ]; echo "determinism_probe_two_processes_identical exit=$?" >> "$ST"
}
lane2() {
  bash $V2/test_v2_loop.sh > $V2/logs/test_v2_loop_driver.log 2>&1; echo "test_v2_loop exit=$?" >> "$ST"
}
lane1 &
L1=$!
lane2 &
L2=$!
wait $L1 $L2
echo CPU_TESTS_DONE >> "$ST"
