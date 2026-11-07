#!/bin/bash
# Ablation bundle (evaluation only, never served): the current src code + the learned models of BASE_BUNDLE, with
# controller_t5.ABLATION set. usage: make_ablation_bundle.sh BASE_BUNDLE NAME "PY_DICT"   e.g. "{'selector': 'off'}"
set -euo pipefail
R=/nvme4/tower-challenge-training/rax_am_20261029/t5
BASE=$1; NAME=$2; AB=$3
cd $R
B=bundles/$NAME
[ -e $B ] && { echo "$B exists"; exit 2; }
mkdir -p $B
cp src/*.py src/*.json $B/
cp -r bundles/$BASE/models $B/
chmod -R u+w $B
grep -q '^ABLATION = {}' $B/controller_t5.py
sed -i "s/^ABLATION = {}.*/ABLATION = $AB  # ABLATION BUNDLE (evaluation only)/" $B/controller_t5.py
grep -n '^ABLATION' $B/controller_t5.py
(cd $B && find . -type f | sort | xargs sha256sum) > bundles/$NAME.sha256
chmod -R a-w $B
echo "BUNDLE $B"
