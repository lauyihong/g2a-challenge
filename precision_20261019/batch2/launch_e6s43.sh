#!/bin/bash
# Batch-2 run 'e6s43': E6 with data seed 43 (E6 noise floor; 4th card because the census rejected E4-PC).
# usage: launch_e6s43.sh GPU        (GPU0-3 only; foreground; refuses a busy GPU, an existing run dir or a held lock)
# Everything is in run_b2.sh 'train' (same directory); this file only fixes the variant.
[ $# -eq 1 ] || { echo "usage: $0 GPU (0-3)" >&2; exit 2; }
exec /bin/bash /nvme4/tower-challenge-training/evaluation/precision_20261019/batch2/run_b2.sh train e6s43 "$1"
