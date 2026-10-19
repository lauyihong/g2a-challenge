#!/bin/sh
# Launch the four diagnostic closed-loop rollouts against a running diag_server.py (CPU, OSMesa).
cd "$(dirname "$0")" || exit 1
for v in none:9120 left_center:9121 back_offset:9122 both:9123; do
  t=${v%%:*}; p=${v##*:}
  nohup /nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python -u closed_loop_diag.py --tag "$t" --port "$p" > "closed_loop_$t.log" 2>&1 &
done
wait
echo ALL_DONE > closed_loop_done.txt
