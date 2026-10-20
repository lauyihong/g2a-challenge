#!/bin/bash
# Batch-2 run 'auxe6': E6 + AUX-src combined (AUX-src beta auto ratio 0.35 on prepared_relabel_v6, E1 normalization, data seed 42).
# usage: launch_auxe6.sh GPU        (GPU0-3 only; foreground; refuses a busy GPU, an existing run dir or a held lock)
# Everything is in run_b2.sh 'train' (same directory); this file only fixes the variant.
[ $# -eq 1 ] || { echo "usage: $0 GPU (0-3)" >&2; exit 2; }
exec /bin/bash /nvme4/tower-challenge-training/evaluation/precision_20261019/batch2/run_b2.sh train auxe6 "$1"
