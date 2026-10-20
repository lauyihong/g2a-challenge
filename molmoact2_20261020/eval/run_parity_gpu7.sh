#!/bin/bash
# run_parity_gpu7.sh -- MolmoAct2-E1 train-to-serve parity gate on GPU7 headroom (2026-10-20). Short test job; not a
# service, not an evaluation of record.
# usage: run_parity_gpu7.sh CHECKPOINT_DIR [SPEC ...]
#   SPEC = model:dtype[:flow], default: ckpt:fp32-amp:flow ckpt:bf16 base:fp32-amp:flow base:bf16
# Rules (2026-10-20 task): holds B/evaluation/precision_20261019/gpu7b.lock (the test-job lock, NOT gpu7.lock of the
#   eval servers) non-blocking for the whole run; before every python process requires >= 35 GiB free on GPU7
#   (nvidia-smi on the card with GPU7's bus id); CUDA_VISIBLE_DEVICES=7; each process caps itself with
#   torch.cuda.set_per_process_memory_fraction(0.40) and runs under timeout 3600 s. Touches no other process/unit.
# Output: molmoact2_20261020/eval/parity/<checkpoint step>/{<model>_<dtype>.json, <model>_<dtype>_preds.npz, logs/}.
# Then: $W/venv/bin/python -I -B $W/eval/parity_report.py --parity-dir $W/eval/parity/<step> --step <step as int>
set -u
B=/nvme4/tower-challenge-training
W=$B/molmoact2_20261020
EV=$W/eval
LOCK=$B/evaluation/precision_20261019/gpu7b.lock
GPU7_BUS=00000001:C7:00.0
CK=${1:?usage: run_parity_gpu7.sh CHECKPOINT_DIR [SPEC ...]}; shift
SPECS=${*:-"ckpt:fp32-amp:flow ckpt:bf16 base:fp32-amp:flow base:bf16"}
[ -f "$CK/pretrained_model/model.safetensors" ] || { echo "REFUSED: no checkpoint at $CK"; exit 2; }
STEP=$(basename "$CK")
case "$STEP" in [0-9][0-9][0-9][0-9][0-9][0-9]) ;; *) echo "REFUSED: checkpoint dir name $STEP is not a 6-digit step"; exit 2;; esac
OUTD=$EV/parity/$STEP
mkdir -p "$OUTD/logs"
exec 9>>"$LOCK"
flock -n 9 || { echo "REFUSED: $LOCK is held by another test job"; exit 3; }
[ "$(nvidia-smi -i 7 --query-gpu=pci.bus_id --format=csv,noheader)" = "$GPU7_BUS" ] || { echo "REFUSED: GPU7 bus id mismatch"; exit 3; }
source "$W/scripts/env.sh"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
for spec in $SPECS; do
  IFS=: read -r model dtype flow <<< "$spec"
  case "$model:$dtype" in ckpt:fp32-amp|ckpt:bf16|base:fp32-amp|base:bf16) ;; *) echo "bad spec $spec"; exit 2;; esac
  free=$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$free" -lt 35840 ]; then echo "$(date -u +%FT%TZ) STOP: GPU7 free ${free} MiB < 35 GiB before $spec"; exit 4; fi
  extra=""; [ "${flow:-}" = flow ] && extra="--flow-loss"
  echo "$(date -u +%FT%TZ) START $spec free=${free}MiB"
  timeout 3600 "$W/venv/bin/python" -I -B "$EV/parity_gate.py" --model "$model" --serve-dtype "$dtype" \
    --checkpoint "$CK" --out "$OUTD" $extra > "$OUTD/logs/${model}_${dtype}.log" 2>&1
  echo "$(date -u +%FT%TZ) END $spec rc=$?"
done
echo "$(date -u +%FT%TZ) ALL_DONE"
