#!/bin/bash
# Batch-2 launcher / queue tests (2026-10-20). Starts nothing: real-GPU checks are read-only (gpucheck), every 'train'
# that could pass runs with B2_DRY_RUN=1 and a fake nvidia-smi, queue tests are dry runs (or a refused non-dry call
# wrapped in timeout 20 while tower-mt2-main2 is active). Writes batch2/results/test_launchers.txt and scratch/.
set -u
B=/nvme4/tower-challenge-training
D=$B/evaluation/precision_20261019/batch2
TS=$(date -u +%Y%m%dT%H%M%SZ)
S=$D/scratch/launcher_tests_$TS
mkdir -p "$S/fakebin" "$D/results"
OUT=$D/results/test_launchers.txt
: > "$OUT"
FAKE=$S/fakebin/nvidia-smi
cat > "$FAKE" <<'EOF'
#!/bin/sh
# fake nvidia-smi for the batch-2 launcher tests: FAKE_GPU_STATE = idle | busy0 (compute app on GPU0) | mem0 (2000 MiB on GPU0)
state=${FAKE_GPU_STATE:-idle}
i=$(echo "$*" | sed -n 's/.*-i \([0-9]*\).*/\1/p')
case "$*" in
  *--query-compute-apps*) [ "$state" = busy0 ] && echo "GPU-fake-0"; exit 0 ;;
  *--query-gpu=uuid*) echo "GPU-fake-$i"; exit 0 ;;
  *--query-gpu=memory.used*) if [ "$state" = mem0 ] && [ "$i" = 0 ]; then echo 2000; else echo 3; fi; exit 0 ;;
esac
exit 1
EOF
chmod +x "$FAKE"
PASS=0; FAIL=0
t() {   # t NAME EXPECTED_RC CMD...   (stdout+stderr -> $S/<n>.out)
  local name=$1 want=$2; shift 2
  local n=$((PASS + FAIL + 1)) rc
  "$@" > "$S/$n.out" 2>&1; rc=$?
  if [ "$rc" = "$want" ]; then PASS=$((PASS + 1)); echo "PASS [$n] $name (rc $rc)" | tee -a "$OUT"
  else FAIL=$((FAIL + 1)); echo "FAIL [$n] $name (rc $rc, expected $want)" | tee -a "$OUT"; fi
  sed 's/^/    | /' "$S/$n.out" | head -8 >> "$OUT"
}
has() {  # has NAME PATTERN FILE
  if grep -q -- "$2" "$3"; then PASS=$((PASS + 1)); echo "PASS $1" | tee -a "$OUT"; else FAIL=$((FAIL + 1)); echo "FAIL $1 (no '$2' in $3)" | tee -a "$OUT"; fi
}
R=$D/run_b2.sh
Q=$D/queue_b2.sh

for g in 4 5 6 7 8; do t "train refused on GPU$g (GPU0-3 only)" 2 /bin/bash "$R" train auxe6 "$g"; done
t "train refused for an unknown variant" 2 /bin/bash "$R" train bogus 0
t "gpucheck GPU5 refused" 2 /bin/bash "$R" gpucheck 5
t "gpucheck GPU0 (real, read-only): busy with MT v2 stage 2 -> refused" 3 /bin/bash "$R" gpucheck 0
t "gpucheck GPU3 (real, read-only): busy with MT v2 stage 2 -> refused" 3 /bin/bash "$R" gpucheck 3
t "fake nvidia-smi hook without B2_DRY_RUN is refused" 2 env B2_NVIDIA_SMI="$FAKE" /bin/bash "$R" train auxe6 0
t "dry: busy GPU0 (compute process) refused" 3 env B2_DRY_RUN=1 B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=busy0 /bin/bash "$R" train auxe6 0
t "dry: GPU0 with 2000 MiB used refused" 3 env B2_DRY_RUN=1 B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=mem0 /bin/bash "$R" train e1twin 0
t "dry: busy GPU0 does not block GPU1" 0 env B2_DRY_RUN=1 B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=busy0 /bin/bash "$R" train e1twin 1
i=0
for v in auxe6 e1twin auxr07 e6s43; do
  t "dry: launch_$v.sh $i on an idle GPU passes all checks" 0 env B2_DRY_RUN=1 B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=idle /bin/bash "$D/launch_$v.sh" "$i"
  has "dry: launch_$v.sh command names variant $v" "--variant $v --name" "$S/$((PASS + FAIL)).out"
  i=$((i + 1))
done
t "launcher usage error without GPU" 2 /bin/bash "$D/launch_auxe6.sh"
t "run_b2.sh name auxr07" 0 /bin/bash "$R" name auxr07
has "registered name of auxr07" "aux_src_r070_s42_g42at15000_cont7500_lr5e6_20261020" "$S/$((PASS + FAIL)).out"

STAGE1=$B/comparison_mt/runs/pi05mt2_t123_events_s42_stage1_20261019
STAGE2=$B/comparison_mt/runs/pi05mt2_t123_events_s42_stage2_20261019
t "queue dry: unit ended + complete run (stage-1 complete.json as stand-in) + idle GPUs -> 4 units planned" 0 \
  env B2_DRY_RUN=1 B2_WAIT_UNIT=tower-prec-b2-test-nonexistent B2_MT2_RUN="$STAGE1" B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=idle \
  B2_POLL_S=1 B2_GPU_WAIT_S=3 B2_LOG="$S/queue_ok.log" /bin/bash "$Q"
for u in auxe6:0 e1twin:1 auxr07:2 e6s43:3; do
  has "queue dry plans tower-prec-b2-${u%%:*} on GPU${u##*:}" "systemd-run --unit tower-prec-b2-${u%%:*} .*launch_${u%%:*}.sh ${u##*:}" "$S/queue_ok.log"
done
has "queue dry: the four launchers passed their dry checks" "B2_DRY_RUN train variant=e6s43 gpu=3" "$S/queue_ok.log"
t "queue dry: MT v2 stage 2 not complete (real stage-2 dir, no complete.json yet) -> nothing started" 4 \
  env B2_DRY_RUN=1 B2_WAIT_UNIT=tower-prec-b2-test-nonexistent B2_MT2_RUN="$STAGE2" B2_NVIDIA_SMI="$FAKE" B2_POLL_S=1 \
  B2_LOG="$S/queue_notcomplete.log" /bin/bash "$Q"
t "queue dry: main2 still active -> bounded wait ends (3 s limit)" 3 \
  env B2_DRY_RUN=1 B2_WAIT_MAX_S=3 B2_POLL_S=1 B2_MT2_RUN="$STAGE1" B2_NVIDIA_SMI="$FAKE" B2_LOG="$S/queue_wait.log" /bin/bash "$Q"
t "queue dry: GPU0 busy after main2 -> bounded GPU wait ends (3 s limit)" 3 \
  env B2_DRY_RUN=1 B2_WAIT_UNIT=tower-prec-b2-test-nonexistent B2_MT2_RUN="$STAGE1" B2_NVIDIA_SMI="$FAKE" FAKE_GPU_STATE=busy0 \
  B2_POLL_S=1 B2_GPU_WAIT_S=3 B2_LOG="$S/queue_gpubusy.log" /bin/bash "$Q"
t "queue non-dry with a test hook is refused at once (timeout 20 guards the test)" 2 \
  timeout 20 env B2_WAIT_UNIT=tower-prec-b2-test-nonexistent /bin/bash "$Q"
t "nothing of batch 2 is running (no tower-prec-b2-* unit active)" 1 sh -c "systemctl list-units --no-legend 'tower-prec-b2-*' | grep -q ."
echo "SUMMARY pass=$PASS fail=$FAIL scratch=$S" | tee -a "$OUT"
[ "$FAIL" = 0 ]
