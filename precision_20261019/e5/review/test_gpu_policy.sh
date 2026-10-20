#!/bin/bash
# CPU-only tests of the rev2 GPU guards (e5_gpu_policy.sh via run_serve_eval6.sh, smoke_serve_v6.sh, run_offline_gate.sh).
# Everything runs with E5_DRY_RUN=1 (checks only) or, for the lock hand-over cases, E5_DRY_RUN=exec (the launcher
# execs 'sleep' instead of the server): no server, no GPU job, no python. nvidia-smi is only queried (read-only).
# Lock files for the tests live in e5/tmp/locktest (E5_TEST_LOCK_DIR); the real gpu7.lock is only probed in one
# informational case (taken and released at once, flock -n). Prints one line per case and TESTS_DONE pass=N fail=M.
set -u
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/e5
T=$D/tmp/locktest
mkdir -p "$T"
: > "$T/gpu7.lock"; : > "$T/gpu4.lock"
mkdir -p "$T/empty"
R=pi05v3_G_events_s42_cont7500_lr5e6_20261015
pass=0; fail=0
run() {  # NAME EXPECTED_RC CMD...
  local name=$1 want=$2; shift 2
  local out rc
  out=$("$@" 2>&1); rc=$?
  if [ "$rc" = "$want" ]; then pass=$((pass + 1)); s=PASS; else fail=$((fail + 1)); s=FAIL; fi
  echo "$s $name rc=$rc want=$want :: $(echo "$out" | tail -n 1 | cut -c1-200)"
}
SE="sh $D/run_serve_eval6.sh"
FREEPORT=9297
ss -ltn | grep -q "[:.]$FREEPORT " && { echo "port $FREEPORT busy, abort"; exit 1; }
BUSYPORT=$(ss -ltnH | awk '{print $4}' | sed 's/.*://' | grep -E '^[0-9]+$' | head -n 1)
export E5_DRY_RUN=1
args() { echo "$1 t-$2 $R final eval-t $3 100 $4 $5"; }
run serve_gpu5_refused       3 env E5_TEST_LOCK_DIR=$T $SE $(args 5 a $FREEPORT .22 zero1)
run serve_gpu6_refused       3 env E5_TEST_LOCK_DIR=$T $SE $(args 6 a $FREEPORT .22 zero1)
run serve_gpu2_refused       3 env E5_TEST_LOCK_DIR=$T E5_ALLOW_GPU=2 $SE $(args 2 a $FREEPORT .22 zero1)
run serve_gpu0_no_allow      3 env E5_TEST_LOCK_DIR=$T $SE $(args 0 a $FREEPORT .22 zero1)
run serve_gpu3_allow_busy    3 env E5_TEST_LOCK_DIR=$T E5_ALLOW_GPU=3 E5_TEST_BUSY=1 $SE $(args 3 a $FREEPORT .22 zero1)
run serve_gpu4_no_allow      3 env E5_TEST_LOCK_DIR=$T $SE $(args 4 a $FREEPORT .22 zero1)
if [ -e $D/../GPU4_OPEN ]; then
  run serve_gpu4_allow_busy  3 env E5_TEST_LOCK_DIR=$T E5_ALLOW_GPU=4 E5_TEST_BUSY=1 $SE $(args 4 a $FREEPORT .22 zero1)
else
  run serve_gpu4_not_open    3 env E5_TEST_LOCK_DIR=$T E5_ALLOW_GPU=4 E5_TEST_BUSY=0 $SE $(args 4 a $FREEPORT .22 zero1)
fi
run serve_gpu7_mem_025       3 env E5_TEST_LOCK_DIR=$T $SE $(args 7 a $FREEPORT .25 zero1)
run serve_gpu7_low_free      3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=29000 $SE $(args 7 a $FREEPORT .22 zero1)
run serve_gpu7_ok            0 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 $SE $(args 7 a $FREEPORT .22 zero1)
run serve_gpu7_ok_mean8      0 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 $SE $(args 7 a $FREEPORT .22 mean8)
run serve_gpu7_no_lockfile   3 env E5_TEST_LOCK_DIR=$T/empty E5_TEST_FREE_MIB=40000 $SE $(args 7 a $FREEPORT .22 zero1)
flock "$T/gpu7.lock" sleep 10 &
HOLDER=$!
sleep 1
run serve_gpu7_lock_held     3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 $SE $(args 7 a $FREEPORT .22 zero1)
run serve_gpu7_lock_none     0 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_LOCK=none $SE $(args 7 a $FREEPORT .22 zero1)
run smoke_gpu7_lock_held     3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_SMOKE_TAG=test1 PORT=$FREEPORT bash $D/smoke_serve_v6.sh
wait $HOLDER
run serve_bad_mode           2 env E5_TEST_LOCK_DIR=$T $SE $(args 7 a $FREEPORT .22 sample3)
run serve_bad_mem            2 env E5_TEST_LOCK_DIR=$T $SE $(args 7 a $FREEPORT abc zero1)
run serve_bad_gpu            2 env E5_TEST_LOCK_DIR=$T $SE $(args 9 a $FREEPORT .22 zero1)
run serve_bad_key            2 env E5_TEST_LOCK_DIR=$T $SE $(args 7 'a;b' $FREEPORT .22 zero1)
run serve_wrong_argc         2 $SE 7 a b
if [ -n "$BUSYPORT" ]; then
  run serve_port_listening   3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 $SE $(args 7 a $BUSYPORT .22 zero1)
fi
# test hooks must be ignored without E5_DRY_RUN=1: call the check function only (it never starts anything)
run policy_hooks_ignored_lowfree 0 env E5_DRY_RUN=0 E5_TEST_FREE_MIB=1 E5_TEST_LOCK_DIR=$T/empty sh -c ". $D/e5_gpu_policy.sh; e5_gpu_check 7 .22 && echo \"lock=\$E5_GPU_LOCK\""
run policy_hooks_honoured_lowfree 3 env E5_DRY_RUN=1 E5_TEST_FREE_MIB=1 E5_TEST_LOCK_DIR=$T sh -c ". $D/e5_gpu_policy.sh; e5_gpu_check 7 .22"
run smoke_gpu5_refused       3 env E5_GPU=5 E5_TEST_LOCK_DIR=$T E5_SMOKE_TAG=test2 PORT=$FREEPORT bash $D/smoke_serve_v6.sh
run smoke_gpu7_ok            0 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_SMOKE_TAG=test3 PORT=$FREEPORT bash $D/smoke_serve_v6.sh
run smoke_bad_tag            2 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_SMOKE_TAG=../smoke PORT=$FREEPORT bash $D/smoke_serve_v6.sh
mkdir "$D/smoke/rev2_test_exists"
run smoke_existing_out       3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_SMOKE_TAG=test_exists PORT=$FREEPORT bash $D/smoke_serve_v6.sh
rmdir "$D/smoke/rev2_test_exists"
run gate_rev1_dump_protected 3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 bash $D/run_offline_gate.sh
run gate_gpu5_refused        3 env E5_GPU=5 E5_TEST_LOCK_DIR=$T E5_DUMP_SUFFIX=_t bash $D/run_offline_gate.sh $R final t_gate
run gate_gpu7_mem_025        3 env E5_MEM=0.25 E5_TEST_LOCK_DIR=$T E5_DUMP_SUFFIX=_t bash $D/run_offline_gate.sh $R final t_gate
run gate_gpu7_ok             0 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_DUMP_SUFFIX=_t bash $D/run_offline_gate.sh $R final t_gate
run gate_existing_tag        3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_DUMP_SUFFIX=_t bash $D/run_offline_gate.sh $R final e5_gate_${R}__final
run gate_unknown_run         2 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_DUMP_SUFFIX=_t bash $D/run_offline_gate.sh no_such_run final t_gate
# lock hand-over (E5_DRY_RUN=exec): the launcher takes the TEST lock on fd 9 and execs 'sleep' in place of the server;
# the exec'd process must keep the launcher's PID and hold the lock, a second launch must be refused, and stopping
# that PID must release the lock.
run exec_needs_test_lockdir 2 env E5_DRY_RUN=exec E5_TEST_FREE_MIB=40000 $SE $(args 7 a $FREEPORT .22 zero1)
env E5_DRY_RUN=exec E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 E5_TEST_SLEEP=20 $SE $(args 7 a $FREEPORT .22 zero1) > "$T/exec.out" 2>&1 &
XPID=$!
sleep 2
echo "INFO exec_test launcher_pid=$XPID out='$(cat "$T/exec.out" | tr '\n' ' ')' comm_now=$(ps -o comm= -p $XPID)"
run exec_pid_preserved       0 grep -q "EXEC_TEST pid=$XPID " "$T/exec.out"
run exec_process_is_sleep    0 sh -c "[ \"\$(ps -o comm= -p $XPID)\" = sleep ]"
run exec_lock_held_by_child  1 flock -n "$T/gpu7.lock" true
run exec_second_launch_refused 3 env E5_TEST_LOCK_DIR=$T E5_TEST_FREE_MIB=40000 $SE $(args 7 b $FREEPORT .22 mean8)
kill -TERM $XPID; wait $XPID 2>/dev/null
run exec_lock_released_after_stop 0 flock -n "$T/gpu7.lock" true
# informational: real GPU7 numbers and a momentary probe of the real gpu7.lock (no assertion)
echo "INFO real_gpu7: $(env E5_DRY_RUN=1 sh $D/run_serve_eval6.sh $(args 7 a $FREEPORT .22 zero1) 2>&1 | tr '\n' ' ' | cut -c1-300)"
rm -f "$T/gpu7.lock" "$T/gpu4.lock" "$T/exec.out"; rmdir "$T/empty" "$T" 2>/dev/null
echo "TESTS_DONE pass=$pass fail=$fail"
