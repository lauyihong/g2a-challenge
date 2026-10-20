#!/bin/bash
# Dummy-batch precision pre-check (2 AdamW steps at peak lr) for fp32+autocast vs bf16 weights, LoRA VLM + full action expert. GPU4 only.
source /nvme4/tower-challenge-training/molmoact2_20261020/scripts/env.sh
CK=$HF_HUB_CACHE/models--allenai--MolmoAct2/snapshots/e432d85f6e039edca44afb93c262f3084ab72a9c
TK=$HF_HUB_CACHE/models--allenai--MolmoAct2-FAST-Tokenizer/snapshots/d45593b4c863d0bc1ca064f8b352fa16b75c38e8
cd $W/tmp
for dt in float32 bfloat16; do
  if [ -n "$(nvidia-smi -i 4 --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU4 busy, abort"; exit 3; fi
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=4 timeout 1500 $W/venv/bin/python -I $W/scripts/verify_env.py --mode grad --lora \
    --ckpt $CK --fast-tok $TK --dtype $dt --chunk 16 --batch 2 --out $W/logs/verify_grad_${dt}_lora.json > $W/logs/verify_grad_${dt}_lora.log 2>&1
  echo "$dt rc=$?"
done
