#!/bin/bash
# Push local rax_t5_20261026 code subdirs to a server (tar over ssh; code only, never data or credentials).
# usage: bash sync.sh aliyun|autodl|both [subdirs...]   (default subdirs: program export eval tools shim rehearse tests)
set -e
cd "$(dirname "$0")"
T=$1; shift
DIRS=${*:-program export eval tools shim rehearse tests}
EX=""; for d in $DIRS; do [ -e "$d" ] && EX="$EX $d"; done
ALI="ssh -o BatchMode=yes -i $HOME/.ssh/aliyun_tower_deploy root@101.132.253.253"
ADL="ssh -o BatchMode=yes -i $HOME/.ssh/mit_media_tower -p 17157 root@connect.westd.seetacloud.com"
if [ "$T" = aliyun ] || [ "$T" = both ]; then
  tar --exclude=__pycache__ -czf - $EX | $ALI 'mkdir -p /nvme4/tower-challenge-training/rax_t5_20261026 && cd /nvme4/tower-challenge-training/rax_t5_20261026 && tar xzf - && echo SYNC_ALIYUN_OK' 2>&1 | grep -v -i "post-quantum\|store now\|upgraded"
fi
if [ "$T" = autodl ] || [ "$T" = both ]; then
  tar --exclude=__pycache__ -czf - $EX | $ADL 'mkdir -p /root/autodl-tmp/tower_sim/rax_t5_20261026 && cd /root/autodl-tmp/tower_sim/rax_t5_20261026 && tar xzf - && echo SYNC_AUTODL_OK'
fi
