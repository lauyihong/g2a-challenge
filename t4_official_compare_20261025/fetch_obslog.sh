#!/usr/bin/env bash
# Copy the two RAX v3 endpoint obslogs from Aliyun (read-only on the server) into ./obslog/.
set -e
cd "$(dirname "$0")"
mkdir -p obslog
for k in t4-2i30-v3 t4-3i30-v3; do
  ssh -o BatchMode=yes -o ConnectTimeout=15 -i ~/.ssh/aliyun_tower_deploy root@101.132.253.253 \
    "cat /nvme4/tower-challenge-training/rax_policy_20261024/shim/serve/obslog/$k.jsonl" > "obslog/$k.jsonl" 2>/dev/null
  echo "$k $(wc -l < "obslog/$k.jsonl") lines"
done
