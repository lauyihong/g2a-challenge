#!/bin/sh
# usage: launch_mt3_v3.sh RUN DEADLINE_UTC --gpus SET --grad-accum K [--est SECONDS] [--resume] [--dry-run]
#                         [--aux-module PATH --aux-weight W]
# Copy-and-extend of launch_mt3.sh / launch_mt3_v2.sh (unchanged), user decision 2026-10-23 ~05:40Z:
#   a   run A  pi05mt3a_t123_events_offsets_s42_20261022    GPUs 0,1,2,3 K=1 (or the fallback GPU1 K=4), trainer mix
#   a2  run A+ pi05mt3a2_t123_events_offsets_s42_20261023   GPUs 0,1,2,3 K=1, trainer mix: --init-params = run A's
#       FINAL params (checkpoints/16800/params, read only), peak lr 5e-6 -> 5e-7, everything else as run A
#   b   run B  pi05mt3b_t123_events_offsets_sf_s42_20261022 GPUs 5,6 K=2 (per-device micro-batch 8), trainer mix_v2
#       (train_mt_v2_mix_v2.py: only GPU6 allowed in addition), + --aux-module/--aux-weight
# Arguments otherwise launch_mt3.sh's COMMON byte for byte (offsets k1/k2 full verification, batch 32, seed 42, warmup
# 100, eval every 2000, 4/16 windows, resume every 5000 keep 2, lighting 0.5, 16800 steps). grad_accum, the device
# count and the trainer file are not identity arguments; global batch 32 and the sampler / lighting / rng streams are
# unchanged. Unit tower-train-mt3RUN (tower-train-mt3a, tower-train-mt3a2, tower-train-mt3b).
RUN=$1; DEADLINE=$2
[ -n "$RUN" ] && [ -n "$DEADLINE" ] || { sed -n 2,14p "$0"; exit 2; }
shift 2
EST=5.0; RESUME=; DRY=; AUXM=; AUXW=; GPUS=; K=
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --grad-accum) K=$2; shift 2 ;;
    --est) EST=$2; shift 2 ;;
    --resume) RESUME=--resume; shift ;;
    --dry-run) DRY=1; shift ;;
    --aux-module) AUXM=$2; shift 2 ;;
    --aux-weight) AUXW=$2; shift 2 ;;
    *) echo "launch_mt3_v3.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
R=/nvme4/tower-challenge-training
STAGE2_INIT=$R/comparison_mt/runs/pi05mt2_t123_events_s42_stage2_20261019/checkpoints/19200/params
A_FINAL=$R/comparison_mt/runs/pi05mt3a_t123_events_offsets_s42_20261022/checkpoints/16800/params
case "$RUN:$GPUS:$K" in
  a:0,1,2,3:1|a:1:4) TR=mix; NAME=pi05mt3a_t123_events_offsets_s42_20261022; INIT=$STAGE2_INIT; LR="--peak-lr 1e-5 --decay-lr 1e-6"; EXTRA=
     [ -z "$AUXM" ] && [ -z "$AUXW" ] || { echo "run a has no auxiliary loss" >&2; exit 2; } ;;
  a2:0,1,2,3:1) TR=mix; NAME=pi05mt3a2_t123_events_offsets_s42_20261023; INIT=$A_FINAL; LR="--peak-lr 5e-6 --decay-lr 5e-7"; EXTRA=
     [ -z "$AUXM" ] && [ -z "$AUXW" ] || { echo "run a2 has no auxiliary loss" >&2; exit 2; }
     [ -f "$R/comparison_mt/runs/pi05mt3a_t123_events_offsets_s42_20261022/complete.json" ] && [ -d "$A_FINAL" ] \
       || { echo "run A final params / complete.json missing" >&2; exit 2; } ;;
  b:5,6:2) TR=mix_v2; NAME=pi05mt3b_t123_events_offsets_sf_s42_20261022; INIT=$STAGE2_INIT; LR="--peak-lr 1e-5 --decay-lr 1e-6"
     [ -n "$AUXM" ] && [ -n "$AUXW" ] || { echo "run b needs --aux-module PATH --aux-weight W" >&2; exit 2; }
     EXTRA="--aux-loss-module $AUXM --aux-loss-weight $AUXW" ;;
  *) echo "launch_mt3_v3.sh: allowed RUN:GPUS:K = a:0,1,2,3:1, a:1:4, a2:0,1,2,3:1, b:5,6:2 (got $RUN:$GPUS:$K)" >&2; exit 2 ;;
esac
OFF="--offset-roots $R/comparison_mt/prepared_offsets/k1 $R/comparison_mt/prepared_offsets/k2 --offset-verify full"
COMMON="--phase-input events --sampling proportional --batch-size 32 --grad-accum $K --seed 42 --warmup-steps 100 --eval-every 2000 --eval-windows 4 --final-windows 16 --resume-every 5000 --resume-keep 2 --lighting-aug-prob 0.5 --steps 16800 $LR --init-params $INIT --deadline-utc $DEADLINE --est-step-seconds $EST"
[ -f "$R/comparison_mt/prepared_offsets/k1/OFFSETS_MANIFEST.json" ] && [ -f "$R/comparison_mt/prepared_offsets/k2/OFFSETS_MANIFEST.json" ] \
  || { echo "offset manifests missing (prepare_offsets_mt.py finalize)" >&2; exit 2; }
UNIT=tower-train-mt3$RUN
set -- systemd-run --unit="$UNIT" --description="pi0.5 MT3 run $RUN $NAME (Task1-3 offsets continued training, GPUs $GPUS K=$K, local only)" \
  --property=Restart=no --property=KillSignal=SIGTERM --property=TimeoutStopSec=600 \
  "$R/evaluation/mt3_20261022/run_mt3_v3.sh" "$GPUS" "$TR" "$NAME" $COMMON $OFF $EXTRA $RESUME
if [ -n "$DRY" ]; then echo "$@"; exit 0; fi
exec "$@"
