#!/bin/bash
# Freeze a RAX-AM Task5 bundle (Aliyun): code (src) + learned models of one training tag + the perception reference.
# usage: make_bundle.sh TAG [NAME]     -> bundles/NAME (default rax-am-t5-TAG) + bundles/NAME.sha256
set -euo pipefail
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
TAG=$1; NAME=${2:-rax-am-t5-$TAG}
cd $R
B=bundles/$NAME
[ -e $B ] && { echo "$B exists (frozen)"; exit 2; }
mkdir -p $B/models
cp src/*.py src/*.json $B/
for V in task5-2_tower_insertion_2 task5-3_tower_insertion_3; do
  for M in exec selcls selrem; do cp models/$TAG/${M}_$V.npz $B/models/; done
  cp models/$TAG/card_$V.json $B/models/
  cp data/perc_ref_$V.npz $B/models/
done
(cd $B && find . -type f | sort | xargs sha256sum) > bundles/$NAME.sha256
chmod -R a-w $B
echo "BUNDLE $B"; cat bundles/$NAME.sha256
