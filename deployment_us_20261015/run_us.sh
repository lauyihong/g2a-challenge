#!/bin/bash
# Start (or restart) the US copy of the G42+hold endpoint on the MIT machine, inside tmux session 'tower':
#   window server  - serve_v3.py (same code and artifacts as Aliyun g42h), RTX 4080, 127.0.0.1:19209
#   window gateway - gateway_us.py, path-protected relay with timestamped close-code logging, 127.0.0.1:19107
#   window tunnel  - our own cloudflared quick tunnel -> gateway (metrics 127.0.0.1:19108)
# usage: bash ~/tower_endpoint/run_us.sh [server|gateway|tunnel|all]
# Uses its own tmux server (tmux -L tower) so the account's existing tmux sessions are untouched; attach with
#   tmux -L tower attach -t tower
# The quick tunnel gets a NEW hostname every time it starts: restarting 'tunnel' invalidates the registered URL.
set -u
. "$HOME/tower_endpoint/env.sh"
R=$TE/root
D=$R/deployment/task32_v3_20261014
WHAT=${1:-all}
TM="tmux -L tower"
$TM has-session -t tower 2>/dev/null || $TM new-session -d -s tower -n shell

start() {  # window name, command
  $TM kill-window -t "tower:$1" 2>/dev/null
  $TM new-window -d -t tower -n "$1" ". $HOME/tower_endpoint/env.sh && $2"
}

if [ "$WHAT" = server ] || [ "$WHAT" = all ]; then
  start server "cd $R && umask 077 && env CUDA_VISIBLE_DEVICES=0 TOWER_ROOT=$R XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95 HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
comparison/vendor/openpi/.venv/bin/python -u $D/serve_v3.py --key pi05-g42h --run pi05v3_G_events_s42_20261014 \
--checkpoint final --policy-id task32-pi05-G15000events-hold100-v1 --port 19209 --done-hold 100 >> $TE/logs/serve_g42h.log 2>&1"
fi
if [ "$WHAT" = gateway ] || [ "$WHAT" = all ]; then
  start gateway "cd $TE && umask 077 && env TE=$TE GATEWAY_PORT=19107 $R/comparison/vendor/openpi/.venv/bin/python -u $TE/gateway_us.py >> $TE/logs/gateway.jsonl 2>> $TE/logs/gateway.err"
fi
if [ "$WHAT" = tunnel ] || [ "$WHAT" = all ]; then
  start tunnel "cd $TE && $TE/bin/cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:19107 --metrics 127.0.0.1:19108 >> $TE/logs/tunnel.log 2>&1"
fi
$TM list-windows -t tower -F '#{window_name} #{pane_pid} #{pane_dead}'
