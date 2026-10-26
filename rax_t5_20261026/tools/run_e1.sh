#!/bin/bash
# rax-t5-20261026 E1 (PREREG_T5_COMPARE + AMEND1): the frozen closed_loop_t5.py (byte-identical copy in eval/e1/) on the
# 6 validation episodes per variant, ONE EPISODE PER PROCESS (AMEND1: the frozen harness auto-resets the env in the
# middle of every episode after the first in one process), under run_job.sh. Episodes whose run already finished are
# skipped; an unfinished leftover directory is moved aside (never reused).
# usage: run_e1.sh ARM LAYER_MODE [VARIANTS...]
#   ARM rax:<bundle>  -> program endpoints via tunnel 18895 (5-2) / 18896 (5-3), policy task5-X-rax-program-<bundle>
#       bc            -> BC eval servers via tunnel 18893 (5-2) / 18894 (5-3), policy task5-X-pi05-T5n30pt-mean8-v1
cd /root/autodl-tmp/tower_sim/rax_t5_20261026
ARM=$1; MODE=$2; shift 2
VS=${*:-task5-3_tower_insertion_3 task5-2_tower_insertion_2}
val() { /root/autodl-tmp/envs/isaacsim51/bin/python -c "
import sys; sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src')
from tower_lab import assets as A; print(' '.join(A.list_episodes('$1', ('validation',))))"; }
for V in $VS; do
  case $ARM in
    rax:*) N=${ARM#rax:}; TAGA=rax_$N; PID=${V:0:7}-rax-program-$N
           case $V in task5-2*) PORT=18895;; task5-3*) PORT=18896;; esac ;;
    bc)    TAGA=bc; PID=${V:0:7}-pi05-T5n30pt-mean8-v1
           case $V in task5-2*) PORT=18893;; task5-3*) PORT=18894;; esac ;;
    *) echo "bad arm $ARM"; exit 2 ;;
  esac
  for E in $(val $V); do
    TAG=e1_${TAGA}_${MODE}_${E:8:6}
    D=eval/e1/results/$TAG/$V
    if [ -f $D/run.json ] && grep -q '"status": "finished"' $D/run.json; then echo "skip finished $TAG $V"; continue; fi
    [ -d $D ] && mv $D ${D}_unfinished_$(date +%s)
    tools/run_job.sh ${TAG}_${V:0:7} 3600 eval/e1/closed_loop_t5.py --variant $V --episodes $E \
      --port $PORT --expected-policy-id $PID --tag $TAG --seconds 210 \
      --track eval/e1/tracks/official_track_${V:0:7}_30hz.json --layer-mode $MODE --gpu 1
  done
done
echo "E1_DONE $ARM $MODE $(date -u)" >> logs/queue_done.txt
