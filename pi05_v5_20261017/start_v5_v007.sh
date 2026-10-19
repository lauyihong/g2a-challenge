#!/bin/bash
# E4 / E2b v007 paired evaluation (2026-10-17): evaluation-only endpoints on GPU2/3 (free after training), localhost
# only, never routed through the gateway. Same serving code and launcher as v007 batch 2 (start_v007_batch2.sh):
# run_serve_eval4.sh -> serve_v4.py (camfix, done_hold 100). Reverse tunnel to AutoDL 18805-18807
# (18804 is the multitask session's port; 9260 is tower-mt-camfix and is not touched).
#   18805 -> 9271  E1+hold100 camfix  (key v007-e1hc: serve_v4 asserts the identity frozen for the seed-0 v007 run)
#   18806 -> 9272  E4+hold100 camfix  (pi05v5_G_events_placeloss3..., final = best = step 7500)
#   18807 -> 9273  E2b+hold100 camfix (pi05v4_G_events_place3only..., final = best = step 7500)
# usage: start_v5_v007.sh start | stop
set -u
cd /nvme4/tower-challenge-training || exit 1
S=/nvme4/tower-challenge-training/evaluation/pi05_v4_20261015/serve
UNITS="tower-eval-v5-e1hc tower-eval-v5-e4hc tower-eval-v5-e2bhc"
if [ "${1:-}" = stop ]; then
  systemctl stop tower-eval-replica-tunnel-v5 $UNITS 2>/dev/null
  sleep 3; systemctl is-active tower-eval-replica-tunnel-v5 $UNITS; exit 0
fi
[ "${1:-}" = start ] || { echo "usage: $0 start|stop" >&2; exit 2; }
for g in 2 3; do
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then echo "GPU$g busy" >&2; exit 3; fi
done
systemd-run --unit=tower-eval-v5-e1hc --collect /bin/sh $S/run_serve_eval4.sh 2 v007-e1hc pi05v3_G_events_s42_cont7500_lr5e6_20261015 final eval-pi05-E1-cont7500-final-hold100-camfix 9271 100 .30
systemd-run --unit=tower-eval-v5-e4hc --collect /bin/sh $S/run_serve_eval4.sh 2 v5-e4hc pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017 final eval-pi05-E4-placeloss3-cont7500-final-hold100-camfix 9272 100 .30
systemd-run --unit=tower-eval-v5-e2bhc --collect /bin/sh $S/run_serve_eval4.sh 3 v5-e2bhc pi05v4_G_events_place3only_s42_cont7500_lr5e6_20261017 final eval-pi05-E2b-place3only-cont7500-final-hold100-camfix 9273 100 .30
for i in $(seq 1 80); do
  n=0; for k in v007-e1hc v5-e4hc v5-e2bhc; do tail -n 3 $S/$k.log 2>/dev/null | grep -q "READY_LOCALHOST 927" && n=$((n+1)); done
  [ $n -eq 3 ] && break
  for u in $UNITS; do systemctl is-active --quiet $u || { echo "FAILED $u"; k=${u#tower-eval-v5-}; tail -n 8 $S/*$k.log; exit 1; }; done
  sleep 15
done
[ $n -eq 3 ] || { echo TIMEOUT; exit 1; }
for k in v007-e1hc v5-e4hc v5-e2bhc; do tail -n 3 $S/$k.log | grep READY_LOCALHOST; done
systemd-run --unit=tower-eval-replica-tunnel-v5 --collect /bin/sh $S/run_replica_tunnel_eval.sh 18805:9271 18806:9272 18807:9273
sleep 8
systemctl is-active tower-eval-replica-tunnel-v5
nvidia-smi -i 2,3 --query-gpu=index,memory.used --format=csv,noheader
