#!/bin/bash
# rax-t5-20261026, Aliyun: eval-only BC services for the pre-registered E2 (dev_t5_v1), never routed.
#   BC = run pi05t45n30pt_t5_events3_mt2ptinit_s42_20261024, best, mean8, identity (the GPU7 official configuration),
#   served by the frozen deployment/task_t45_20261023/run_serve_t45n30pt.sh -> serve_t45n30pt.py (unchanged), new keys.
#   tower-raxcmp-bc-t5-2 GPU G 127.0.0.1:9310 ; tower-raxcmp-bc-t5-3 GPU G 127.0.0.1:9311 (G = 6: user 10-26 05:4xZ, GPU2,3 go to T4)
#   tower-raxcmp-bc-tunnel  AutoDL 18893 -> 9310, 18894 -> 9311 (frozen run_replica_tunnel_eval.sh)
# Touches only these units. usage: svc_bc_e2.sh start GPU | stop | tunnel | untunnel | status
set -u
B=/nvme4/tower-challenge-training
D=$B/deployment/task_t45_20261023
TR=$D/tracks/official
RUN=$B/comparison_mt/runs/pi05t45n30pt_t5_events3_mt2ptinit_s42_20261024
TUN=$B/evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh
LOGD=$B/rax_t5_20261026/shim/serve; mkdir -p $LOGD
case "$1" in
start)
  G=$2
  for V in 2 3; do
    U=tower-raxcmp-bc-t5-$V; PORT=931$((V - 2))
    systemctl is-active --quiet $U && { echo "$U already active"; continue; }
    T=$TR/official_track_task5-${V}_30hz.json; S=$(sha256sum $T | cut -c1-64)
    systemd-run --unit=$U --collect -p LimitNOFILE=65536 -p WorkingDirectory=$B \
      --description="rax-t5 E2 eval-only BC server task5-$V (not routed)" \
      /bin/sh -c "exec /bin/sh $D/run_serve_t45n30pt.sh 30 t5 identity $G raxcmp-t5-${V}n30pt $RUN best task5-$V-pi05-T5n30pt-mean8-v1 $PORT 0.25 mean8 $T $S >> $LOGD/bc_t5-$V.log 2>&1"
    echo "started $U (GPU$G:$PORT)"
  done ;;
stop) for V in 2 3; do systemctl is-active --quiet tower-raxcmp-bc-t5-$V && systemctl stop tower-raxcmp-bc-t5-$V && echo "stopped tower-raxcmp-bc-t5-$V"; done; true ;;
tunnel)
  systemctl is-active --quiet tower-raxcmp-bc-tunnel && { echo tunnel active; exit 0; }
  systemd-run --unit=tower-raxcmp-bc-tunnel --collect -p Restart=on-failure -p RestartSec=30 \
    --description="rax-t5 E2 BC eval-only reverse tunnel AutoDL 18893->9310 18894->9311" /bin/sh $TUN 18893:9310 18894:9311
  sleep 5; systemctl is-active tower-raxcmp-bc-tunnel ;;
untunnel) systemctl stop tower-raxcmp-bc-tunnel; true ;;
status) systemctl list-units --type=service --no-legend | grep -E 'tower-raxcmp-bc' ;;
*) echo "usage: $0 start GPU | stop | tunnel | untunnel | status"; exit 2 ;;
esac
