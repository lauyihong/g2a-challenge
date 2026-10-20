"""Greeting check for the MolmoAct2-E1 v007 round (2026-10-20). Local replica only; not an official score.

Connects to ws://127.0.0.1:PORT (the reverse tunnel to the Aliyun serve_molmo eval endpoint), reads ONLY the metadata
greeting, closes. No reset, no infer request. Exit 0 if policy_id, plugin, plugin_version, inference mode, serve
dtype, done-hold, seed mode and dryrun=False match; 4 on mismatch; 5 if unreachable. Prints one line:
GREETING_OK / GREETING_MISMATCH / GREETING_UNREACHABLE.

usage: python -I -B greeting_probe_molmo.py --port 18816 --policy-id ID --mode mean8 --dtype fp32-amp [--hold 100]
       [--protocol-dir /root/autodl-tmp/tower_sim/reference/protocol]
"""
import sys
sys.dont_write_bytecode = True
import json
import argparse

PLUGIN = 'task32-molmoact2-e1-camfix'      # serve_molmo.PLUGIN

ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--policy-id', required=True)
ap.add_argument('--mode', choices=['mean8', 'sample'], required=True)
ap.add_argument('--dtype', choices=['fp32-amp', 'bf16', 'fp32'], required=True)
ap.add_argument('--hold', type=int, default=100)
ap.add_argument('--protocol-dir', default='/root/autodl-tmp/tower_sim/reference/protocol')
a = ap.parse_args()
sys.path.insert(0, a.protocol_dir)
from tower_protocol import MAX_BYTES, unpack            # noqa: E402
from websockets.sync.client import connect             # noqa: E402

try:
    with connect(f'ws://127.0.0.1:{a.port}', compression=None, max_size=MAX_BYTES, open_timeout=30) as ws:
        md = unpack(ws.recv(timeout=60))
except Exception as e:  # noqa: BLE001 - any failure to reach the endpoint
    print('GREETING_UNREACHABLE', a.port, type(e).__name__, flush=True)
    sys.exit(5)
pm = md.get('policy_metadata') or {}
seen = dict(policy_id=md.get('policy_id'), plugin=md.get('plugin'), plugin_version=md.get('plugin_version'),
            inference_mode=pm.get('inference_mode'), serve_dtype=pm.get('serve_dtype'), done_hold_steps=pm.get('done_hold_steps'),
            dryrun=pm.get('dryrun'), seed_mode=md.get('seed_mode'), method=pm.get('method'),
            artifact_identity=str(md.get('artifact_identity'))[:23])
want = dict(policy_id=a.policy_id, plugin=PLUGIN,
            plugin_version=f'1-{a.mode}-{a.dtype}' + (f'-hold{a.hold}' if a.hold else ''),
            inference_mode=a.mode, serve_dtype=a.dtype, done_hold_steps=a.hold, dryrun=False, seed_mode='sample_seed',
            method='molmoact2')
bad = {k: (seen[k], v) for k, v in want.items() if seen[k] != v}
print('GREETING_OK' if not bad else 'GREETING_MISMATCH', a.port, json.dumps(seen, sort_keys=True),
      json.dumps(bad, sort_keys=True) if bad else '', flush=True)
sys.exit(0 if not bad else 4)
