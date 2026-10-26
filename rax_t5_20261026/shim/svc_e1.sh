#!/bin/bash
# rax-t5-20261026, Aliyun: eval-only program endpoints for the pre-registered E1 (never routed) + reverse tunnel.
#   tower-rax-t5e1-2-<B> CPU 127.0.0.1:9486 (task5-2, bundle B) ; tower-rax-t5e1-3-<B> CPU 127.0.0.1:9487 (task5-3)
#   tower-raxt5-e1-tunnel  AutoDL 18895 -> 9486, 18896 -> 9487 (9496-9498 / 18891-18892 are grip-state-cls) (frozen run_replica_tunnel_eval.sh)
# Touches only these units. usage: svc_e1.sh start BUNDLE_NAME | stop | tunnel | untunnel | status
set -u
B=/nvme4/tower-challenge-training
RP=$B/rax_t5_20261026
TR=$B/deployment/task_t45_20261023/tracks/official
TUN=$B/evaluation/pi05_v4_20261015/serve/run_replica_tunnel_eval.sh
case "$1" in
start)
  N=$2; [ -d $RP/bundles/$N ] || { echo "no bundle $N"; exit 2; }
  bash $RP/shim/start_endpoint_t5.sh t5e1-2-$N task5-2-rax-program-$N 9486 $RP/bundles/$N $TR/official_track_task5-2_30hz.json
  bash $RP/shim/start_endpoint_t5.sh t5e1-3-$N task5-3-rax-program-$N 9487 $RP/bundles/$N $TR/official_track_task5-3_30hz.json ;;
stop)
  for u in $(systemctl list-units --type=service --state=active --no-legend | awk '{print $1}' | grep '^tower-rax-t5e1-'); do
    systemctl stop $u && echo "stopped $u"; done; true ;;
tunnel)
  systemctl is-active --quiet tower-raxt5-e1-tunnel && { echo tunnel active; exit 0; }
  systemd-run --unit=tower-raxt5-e1-tunnel --collect -p Restart=on-failure -p RestartSec=30 \
    --description="rax-t5 E1 eval-only reverse tunnel AutoDL 18895->9486 18896->9487" /bin/sh $TUN 18895:9486 18896:9487
  sleep 5; systemctl is-active tower-raxt5-e1-tunnel ;;
untunnel) systemctl stop tower-raxt5-e1-tunnel; true ;;
status) systemctl list-units --type=service --no-legend | grep -E 'tower-rax-t5e1-|tower-raxt5-e1-tunnel' ;;
*) echo "usage: $0 start BUNDLE | stop | tunnel | untunnel | status"; exit 2 ;;
esac
