#!/bin/bash
# Freeze the program directory into bundles/<NAME>/ (delivered files only) and print the bundle file list sha.
# usage: freeze_bundle_t5.sh NAME
set -euo pipefail
cd "$(dirname "$0")/.."
N=$1; D=bundles/$N
[ -e "$D" ] && { echo "$D exists (frozen bundles are never overwritten)"; exit 2; }
mkdir -p $D
for f in controller_t5.py constants_t5.py perception_t5.py perception.py camera.py geom.py kin2.py runtime.py \
         cameras_t5.json nero_left_chain.json nero_back_chain.json plan_t5.json plan_task5-2_tower_insertion_2.npz \
         plan_task5-3_tower_insertion_3.npz; do cp program/$f $D/; done
chmod -R a-w $D
(cd $D && sha256sum * > ../$N.sha256) && echo "BUNDLE $N $(sha256sum bundles/$N.sha256 | cut -c1-64)"
