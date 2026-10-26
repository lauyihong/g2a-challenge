#!/bin/sh
# usage: launch_t4s_torch.sh [--gpus 2,3|0,1,2,3] [--preflight N] [--resume] [--dry-run]          (2026-10-26)
# T4 push-stroke run (PREREG_T4S.md + PREREG_T4S_AMEND1.md, user decision 2026-10-26 ~05:3xZ: GPUs 2,3 after the T5
# continuation, GPU preflight first): launch_t4v2_torch.sh with ONE change, --phase-input strokes (mt_phase-t4s1,
# t45_20261023/mt_phase_t4.py) instead of none; run pi05t45n30pt_t4s1_strokes_mt2ptinit_s42_20261026, unit
# tower-train-t4spt (preflight: tower-train-t4spt-pf). Everything else as T4 v2: v2 norms override (dims 7/15),
# --eval-noise-per-task, 16800 steps, lr 2e-5 -> 2e-6, warmup 100, lighting 0.5, seed 42, eval every 2000 (4 windows),
# final 16, fp32_autocast, MT2 PyTorch init, resume every 6000. Refuses unless both pre-registration files match their
# sha256 sidecars.
GPUS=2,3; PF=; RESUME=; DRY=
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --preflight) PF=$2; shift 2 ;;
    --resume) RESUME=--resume; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "launch_t4s_torch.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
case "$GPUS" in 2,3|0,1,2,3) ;; *) echo "launch_t4s_torch.sh: --gpus 2,3 | 0,1,2,3" >&2; exit 2 ;; esac
R=/nvme4/tower-challenge-training
D=/nvme2/tower-challenge-data/t45/prepared30_t4
P=$D/data_protocol_n30_t4.json; N=$D/norms_n30_t4.npz; N2=$D/norms_n30_t4_v2.npz
W=$R/t45_20261023/pytorch/mt2_stage2_19200_pt
PR=$R/t45_20261023/PREREG_T4S.md; PA=$R/t45_20261023/PREREG_T4S_AMEND1.md
for f in "$P" "$N" "$N2" "${P%.json}.sha256" "${N%.npz}.sha256" "${N2%.npz}.sha256" "$W/model.safetensors" \
         "$PR" "${PR%.md}.sha256" "$PA" "${PA%.md}.sha256" "$R/t45_20261023/mt_phase_t4.py"; do
  [ -f "$f" ] || { echo "launch_t4s_torch.sh: $f missing" >&2; exit 2; }; done
[ "$(sha256sum "$P" | cut -d' ' -f1)" = "$(cat "${P%.json}.sha256")" ] || { echo "protocol sha256 sidecar mismatch" >&2; exit 2; }
[ "$(sha256sum "$N" | cut -d' ' -f1)" = "$(cat "${N%.npz}.sha256")" ] || { echo "norms sha256 sidecar mismatch" >&2; exit 2; }
[ "$(sha256sum "$N2" | cut -d' ' -f1)" = "$(cat "${N2%.npz}.sha256")" ] || { echo "norms v2 sha256 sidecar mismatch" >&2; exit 2; }
[ "$(sha256sum "$PR" | cut -d' ' -f1)" = "$(cat "${PR%.md}.sha256")" ] || { echo "PREREG_T4S sha256 sidecar mismatch" >&2; exit 2; }
[ "$(sha256sum "$PA" | cut -d' ' -f1)" = "$(cat "${PA%.md}.sha256")" ] || { echo "PREREG_T4S_AMEND1 sha256 sidecar mismatch" >&2; exit 2; }
NAME=pi05t45n30pt_t4s1_strokes_mt2ptinit_s42_20261026
UNIT=tower-train-t4spt
EXTRA="--steps 16800"
if [ -n "$PF" ]; then NAME=pf_${NAME}; UNIT=tower-train-t4spt-pf; EXTRA="--preflight $PF"; fi
ARGS="--tasks t4 --protocol $P --norms $N --norms-override $N2 --norms-override-dims 7,15 --eval-noise-per-task --phase-input strokes --batch-size 32 --grad-accum 1 --peak-lr 2e-5 --decay-lr 2e-6 --warmup-steps 100 --eval-every 2000 --eval-windows 4 --final-windows 16 --lighting-aug-prob 0.5 --seed 42 --init-weights $W --precision fp32_autocast --resume-every 6000"
set -- systemd-run --unit="$UNIT" --description="pi0.5 PyTorch T4 push strokes (mt_phase-t4s1) native 30 Hz $NAME (GPUs $GPUS, local only)" \
  --property=Restart=no --property=KillSignal=SIGTERM --property=TimeoutStopSec=600 --property=LimitNOFILE=1048576 \
  "$R/t45_20261023/pytorch/run_t45_torch.sh" "$GPUS" "$NAME" $ARGS $EXTRA $RESUME
if [ -n "$DRY" ]; then echo "$@"; exit 0; fi
exec "$@"
