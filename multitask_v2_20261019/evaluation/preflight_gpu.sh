#!/bin/sh
# usage: preflight_gpu.sh [A_GPUS] [B_GPUS]          defaults: A_GPUS=0,1,2,3  B_GPUS=4   ('none' skips that preflight)
# GPU preflights of train_mt_v2.py with the real model (3 steps on one repeated batch of 32 with every task, all
# checks, run dirs deleted by the trainer; reports in evaluation/mt_v2_20261019/reports/, logs in logs/<name>.log):
#   A  main configuration:    A_GPUS, events, proportional, global batch 32, K = 4 / #A_GPUS (8 per GPU per
#      micro-batch); with several GPUs: data_parallel_check (N-GPU loss/gradient vs GPU A[0] alone + batch-shape floor);
#   B  control configuration: B_GPUS, none, proportional, global batch 32, K = 4 / #B_GPUS: with K > 1 the
#      accumulation check (accumulated loss/gradient vs openpi's single step on the same windows, negative control,
#      batch-shape floor).
# Both include the resumable-checkpoint round trip (~30 GiB written, restored, compared bitwise, deleted). A and B run
# in parallel when their GPU lists are disjoint, else one after the other. Exit 0 only if every preflight run passed.
R=/nvme4/tower-challenge-training
A_GPUS=${1:-0,1,2,3}; B_GPUS=${2:-4}
D=$(date -u -d '+3 hours' +%Y-%m-%dT%H:%M:%S+00:00)
C="--sampling proportional --batch-size 32 --preflight 3 --eval-windows 4 --final-windows 16 --deadline-utc $D"

k_of() {    # grad-accum K for a GPU list: 8 windows per GPU per micro-batch, global batch 32
  n=$(echo "$1" | tr ',' '\n' | grep -c .)
  case "$n" in 1) echo 4 ;; 2) echo 2 ;; 4) echo 1 ;; *) echo "preflight_gpu.sh: $n GPUs cannot split the global batch 32 into 8 per GPU" >&2; echo 0 ;; esac
}
tag_of() { echo "$1" | tr -d ','; }
run_a() { K=$(k_of "$A_GPUS"); [ "$K" -gt 0 ] || return 2
  "$R/evaluation/mt_v2_20261019/run_mt2.sh" "$A_GPUS" "test_pf_events_g$(tag_of "$A_GPUS")_k$K" --phase-input events --grad-accum "$K" $C; }
run_b() { K=$(k_of "$B_GPUS"); [ "$K" -gt 0 ] || return 2
  "$R/evaluation/mt_v2_20261019/run_mt2.sh" "$B_GPUS" "test_pf_noevents_g$(tag_of "$B_GPUS")_k$K" --phase-input none --grad-accum "$K" $C; }

overlap=no
for a in $(echo "$A_GPUS" | tr ',' ' '); do for b in $(echo "$B_GPUS" | tr ',' ' '); do [ "$a" = "$b" ] && overlap=yes; done; done
EA=skipped; EB=skipped
if [ "$A_GPUS" = none ]; then [ "$B_GPUS" = none ] || { run_b; EB=$?; }
elif [ "$B_GPUS" = none ]; then run_a; EA=$?
elif [ "$overlap" = yes ]; then run_a; EA=$?; run_b; EB=$?
else run_a & PA=$!; run_b & PB=$!; wait $PA; EA=$?; wait $PB; EB=$?
fi
echo "preflight A($A_GPUS) exit=$EA B($B_GPUS) exit=$EB"
for e in $EA $EB; do [ "$e" = skipped ] || [ "$e" = 0 ] || exit 1; done
