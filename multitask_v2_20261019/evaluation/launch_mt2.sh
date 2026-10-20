#!/bin/sh
# usage: launch_mt2.sh RUN DEADLINE_UTC [--gpus LIST] [--est SECONDS] [--resume] [--dry-run]   (NOT run by the preparing session)
# RUN = main1 | main2 | control1 | control2. Starts the run as a transient systemd unit tower-mt2-RUN (survives SSH),
# through run_mt2.sh. Settings (user decisions 2026-10-19): full Task1-3 data (6 variants, 241 training episodes,
# 235,282 training windows), task sampling proportional to training windows, global batch 32, seed 42, warmup 100,
# validation every 2000 steps (4 windows per validation episode; 16 at the end), resumable checkpoints every 5000
# steps (last 2 kept), best + final params. Exposure = E1's 7.84 epochs per task:
#   stage 1: 38,400 steps x 32 = 1,228,800 samples = 5.22 epochs, peak lr 2e-5 cosine to 2e-6 (sqrt(32/8) x E1's 1e-5);
#   stage 2: +19,200 steps x 32 = 614,400 samples = +2.61 epochs, from stage 1's FINAL params, peak 1e-5 -> 1e-6.
#   main    = --phase-input events (mt_phase gripper-event counters); control = --phase-input none.
# --gpus LIST: comma list of nvidia-smi indices from 0-4 (default: main 0,1,2,3, control 4; e.g. 0,1,3,4 while GPU2 is
#   taken by another project). Always 8 windows per GPU per micro-batch: K = 32 / (8 x #GPUs) = 1 (4 GPUs), 2 (2), 4 (1);
#   3 GPUs cannot split 32 and are refused. --est: seconds per step for the trainer's time plan (default by #GPUs from
#   the GPU preflights + margin: 4 -> 1.35, 2 -> 2.6, 1 -> 5.0; better: per_step_after_compile of the preflight report
#   of the same GPU list + ~5 %). --resume continues a stopped run (the GPU list may differ; the arguments that define
#   the run may not). --dry-run prints the command instead of starting it.
# DEADLINE_UTC: ISO with offset; the trainer refuses a step count that does not fit the deadline.
RUN=$1; DEADLINE=$2
[ -n "$RUN" ] && [ -n "$DEADLINE" ] || { sed -n 2,18p "$0"; exit 2; }
shift 2
GPUS=; EST=; RESUME=; DRY=
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --est) EST=$2; shift 2 ;;
    --resume) RESUME=--resume; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "launch_mt2.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
R=/nvme4/tower-challenge-training
M=$R/comparison_mt/runs
S1E=pi05mt2_t123_events_s42_stage1_20261019;   S2E=pi05mt2_t123_events_s42_stage2_20261019
S1N=pi05mt2_t123_noevents_s42_stage1_20261019; S2N=pi05mt2_t123_noevents_s42_stage2_20261019
COMMON="--sampling proportional --batch-size 32 --seed 42 --warmup-steps 100 --eval-every 2000 --eval-windows 4 --final-windows 16 --resume-every 5000 --resume-keep 2 --deadline-utc $DEADLINE"
case "$RUN" in
  main1)    DEFGPUS=0,1,2,3; NAME=$S1E; ARGS="--phase-input events --steps 38400 --peak-lr 2e-5 --decay-lr 2e-6" ;;
  main2)    DEFGPUS=0,1,2,3; NAME=$S2E; ARGS="--phase-input events --steps 19200 --peak-lr 1e-5 --decay-lr 1e-6 --init-params $M/$S1E/checkpoints/38400/params" ;;
  control1) DEFGPUS=4; NAME=$S1N; ARGS="--phase-input none --steps 38400 --peak-lr 2e-5 --decay-lr 2e-6" ;;
  control2) DEFGPUS=4; NAME=$S2N; ARGS="--phase-input none --steps 19200 --peak-lr 1e-5 --decay-lr 1e-6 --init-params $M/$S1N/checkpoints/38400/params" ;;
  *) echo "unknown RUN $RUN" >&2; exit 2 ;;
esac
GPUS=${GPUS:-$DEFGPUS}
N=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
case "$N" in
  1) K=4; DEF=5.0 ;;
  2) K=2; DEF=2.6 ;;
  4) K=1; DEF=1.35 ;;
  *) echo "launch_mt2.sh: $N GPUs ($GPUS) cannot split the global batch 32 into 8 per GPU per micro-batch" >&2; exit 2 ;;
esac
EST=${EST:-$DEF}
UNIT=tower-mt2-$RUN
set -- systemd-run --unit="$UNIT" --description="Multi-task pi0.5 v2 $NAME (Task1-3, local training only)" \
  --property=Restart=no --property=KillSignal=SIGTERM --property=TimeoutStopSec=600 \
  "$R/evaluation/mt_v2_20261019/run_mt2.sh" "$GPUS" "$NAME" $ARGS --grad-accum "$K" $COMMON --est-step-seconds "$EST" $RESUME
if [ -n "$DRY" ]; then echo "$@"; exit 0; fi
exec "$@"
