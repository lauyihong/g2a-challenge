#!/bin/bash
# Batch-2 run 'e1twin': E1 twin (E1 recipe, data seed 43).
# usage: launch_e1twin.sh GPU        (GPU0-3 only; foreground; refuses a busy GPU, an existing run dir or a held lock)
# Everything is in run_b2.sh 'train' (same directory); this file only fixes the variant.
[ $# -eq 1 ] || { echo "usage: $0 GPU (0-3)" >&2; exit 2; }
exec /bin/bash /nvme4/tower-challenge-training/evaluation/precision_20261019/batch2/run_b2.sh train e1twin "$1"
