#!/bin/bash
# Downloads MolmoAct2 base weights + FAST tokenizer via hf-mirror into $HF_HOME (bounded retries).
source /nvme4/tower-challenge-training/molmoact2_20261020/scripts/env.sh
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
HF=/nvme4/tower-challenge-training/.venv/bin/hf
date -u +"start %FT%TZ"
for attempt in 1 2 3 4 5; do
  echo "attempt $attempt"
  $HF download allenai/MolmoAct2 --revision e432d85f6e039edca44afb93c262f3084ab72a9c --max-workers 8 && \
  $HF download allenai/MolmoAct2-FAST-Tokenizer --revision d45593b4c863d0bc1ca064f8b352fa16b75c38e8 && { date -u +"done %FT%TZ"; exit 0; }
  sleep 20
done
date -u +"FAILED %FT%TZ"; exit 1
