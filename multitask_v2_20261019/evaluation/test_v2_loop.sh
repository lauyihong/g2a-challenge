#!/usr/bin/env bash
# CPU end-to-end tests of comparison_mt/train_mt_v2.py (the real main/_main/preflight code paths) with openpi's 'dummy'
# Gemma variants (--cpu-test-model dummy), JAX on ONE XLA host device (JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES=;
# several host devices are not usable with jax 0.5.3's XLA:CPU, see test_v2_model.py; data parallelism is checked on
# the GPUs by the preflight). Runs go to evaluation/mt_v2_20261019/test_runs/, reports to
# evaluation/mt_v2_20261019/reports/cpu_tests/, logs to evaluation/mt_v2_20261019/logs/loop_*.log; compare_loop_runs.py
# checks the results; the test runs are deleted at the end (the reports and logs stay).
#   L1 cpu_full      events, proportional, global batch 8, K=2, 6 steps, eval every 2, resume every 2 (keep 2)
#   L2 cpu_resume    the same, stopped by the test hook after step 5, then --resume -> must equal L1 bit for bit
#   L3 preflight     events, proportional, K=2 (grad-accum check vs openpi step + negative control, resume round trip)
#   L4 smoke         none, sqrt, K=1 (train_mt.py's path, scripted selection, every end-of-run branch)
#   L5 cpu_stage2    --init-params = L1's final params, K=1, peak 1e-5 (loaded params == checkpoint)
#   L6 refusals      --resume with a changed argument; stage 2 with another phase input; GPU5 / GPU7 requested
set -u
cd /nvme4/tower-challenge-training
PY=comparison/vendor/openpi/.venv/bin/python
V2=evaluation/mt_v2_20261019
LOG=$V2/logs
RUNS=$V2/test_runs
REP=$V2/reports/cpu_tests
mkdir -p "$LOG" "$REP"
for r in cpu_full cpu_resume cpu_stage2 cpu_stage2_bad cpu_pf cpu_smoke; do rm -rf "$RUNS/$r"; done
DEADLINE=$(date -u -d '+1 day' +%Y-%m-%dT%H:%M:%S+00:00)
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MT2_CPU_DEVICES=1
RUN="nice -n 19 taskset -c 0-47,96-143 $PY -u comparison_mt/train_mt_v2.py --cpu-test-model dummy --cpu-devices 1 --runs-root $RUNS --report-dir $REP --deadline-utc $DEADLINE"
COMMON="--phase-input events --sampling proportional --batch-size 8 --grad-accum 2 --steps 6 --eval-every 2 --eval-windows 1 --final-windows 1 --resume-every 2 --resume-keep 2"
status() { echo "$1 exit=$2" | tee -a "$LOG/loop_status.txt"; }
: > "$LOG/loop_status.txt"

$RUN --name cpu_full $COMMON > "$LOG/loop_L1_full.log" 2>&1; status L1_full $?
$RUN --name cpu_resume $COMMON --stop-after-step 5 > "$LOG/loop_L2a_stop.log" 2>&1; status L2a_stop_expect4 $?
ls -R $RUNS/cpu_resume/resume $RUNS/cpu_resume/checkpoints > "$LOG/loop_L2a_dirs.txt" 2>&1
$RUN --name cpu_resume $COMMON --resume > "$LOG/loop_L2b_resume.log" 2>&1; status L2b_resume $?
$RUN --name cpu_pf --phase-input events --sampling proportional --batch-size 8 --grad-accum 2 --preflight 2 --eval-windows 1 --final-windows 1 > "$LOG/loop_L3_preflight.log" 2>&1; status L3_preflight $?
$RUN --name cpu_smoke --phase-input none --sampling sqrt --batch-size 8 --grad-accum 1 --smoke --steps 3 --eval-every 1 --eval-windows 1 --final-windows 1 > "$LOG/loop_L4_smoke.log" 2>&1; status L4_smoke $?
$RUN --name cpu_stage2 --phase-input events --sampling proportional --batch-size 8 --grad-accum 1 --steps 2 --eval-every 1 --eval-windows 1 --final-windows 1 --peak-lr 1e-5 --warmup-steps 1 --resume-every 0 --init-params $RUNS/cpu_full/checkpoints/6/params > "$LOG/loop_L5_stage2.log" 2>&1; status L5_stage2 $?
# L6 refusals (each must fail before training)
$RUN --name cpu_full $COMMON --seed 43 --resume > "$LOG/loop_L6a_resume_changed_arg.log" 2>&1; status L6a_expect_nonzero $?
$RUN --name cpu_stage2_bad --phase-input none --sampling proportional --batch-size 8 --steps 2 --eval-every 1 --eval-windows 1 --final-windows 1 --resume-every 0 --init-params $RUNS/cpu_full/checkpoints/6/params > "$LOG/loop_L6b_stage2_phase_mismatch.log" 2>&1; status L6b_expect_nonzero $?
# GPU5 / GPU7: refused by the import-time guard before nvidia-smi or JAX is touched (index outside ALLOWED_GPUS)
env -u JAX_PLATFORMS CUDA_VISIBLE_DEVICES=5 timeout 60 $PY comparison_mt/train_mt_v2.py --name x --steps 1 --deadline-utc $DEADLINE > "$LOG/loop_L6c_gpu5_refused.log" 2>&1; status L6c_expect_nonzero $?
env -u JAX_PLATFORMS CUDA_VISIBLE_DEVICES=7 timeout 60 $PY comparison_mt/train_mt_v2.py --name x --steps 1 --deadline-utc $DEADLINE > "$LOG/loop_L6d_gpu7_refused.log" 2>&1; status L6d_expect_nonzero $?
$PY -B $V2/compare_loop_runs.py > "$LOG/loop_compare.log" 2>&1; status compare $?
echo LOOP_TESTS_DONE >> "$LOG/loop_status.txt"
