"""Greeting check for the MT v2 v007 round (2026-10-20). Local replica only; not an official score.
Modelled on precision_20261019/e6aux_v007/greeting_probe.py (not edited).

Connects to ws://127.0.0.1:PORT (the reverse tunnel to the Aliyun serve_mt2.py eval endpoint), reads ONLY the
metadata greeting, closes. No reset, no infer request. Checks:
  plugin task123-pi05-mt2-events-camfix, plugin_version 1-<mode>, policy_metadata.inference_mode == mode,
  policy_metadata.phase_input == events, seed_mode sample_seed, policy_id in --allowed-ids (and == --policy-id when
  given, i.e. pinned after the first greeting), artifact identity prefix == --identity when given, and
  config_metadata.track_sha256 == sha256 of --track (the official Task3-2 10 Hz track the v007 runner uses).
Exit 0 if all match; 4 on mismatch; 5 if unreachable. Prints one line: GREETING_OK / GREETING_MISMATCH /
GREETING_UNREACHABLE <port> <seen json> <mismatches json>; on success also 'POLICY_ID=<id> IDENTITY=<prefix>' as a
second line.

usage: python -I -B greeting_probe_mt2.py --port 18814 --mode mean8 \
           --allowed-ids eval-pi05-MT2-s2final-camfix-mean8,eval-pi05-MT2-s1final-camfix-mean8 [--policy-id ID] [--identity P]
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import hashlib  # noqa: E402
import argparse  # noqa: E402

PLUGIN = 'task123-pi05-mt2-events-camfix'
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--mode', choices=['mean8', 'sample10'], required=True)
ap.add_argument('--allowed-ids', required=True)
ap.add_argument('--policy-id', default=None)
ap.add_argument('--identity', default=None, help='artifact_identity prefix (23 chars) pinned by an earlier greeting')
ap.add_argument('--track', default='/root/autodl-tmp/tower_sim/reference/protocol/task3-2_track_10hz.json')
ap.add_argument('--protocol-dir', default='/root/autodl-tmp/tower_sim/reference/protocol')
a = ap.parse_args()
sys.path.insert(0, a.protocol_dir)
from tower_protocol import MAX_BYTES, unpack  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

try:
    with connect(f'ws://127.0.0.1:{a.port}', compression=None, max_size=MAX_BYTES, open_timeout=30) as ws:
        md = unpack(ws.recv(timeout=60))
except Exception as e:  # noqa: BLE001 - any failure to reach the endpoint
    print('GREETING_UNREACHABLE', a.port, type(e).__name__, flush=True)
    sys.exit(5)
with open(a.track, 'rb') as f:
    track_sha = hashlib.sha256(f.read()).hexdigest()
pm = md.get('policy_metadata') or {}
seen = dict(policy_id=md.get('policy_id'), plugin=md.get('plugin'), plugin_version=md.get('plugin_version'),
            inference_mode=pm.get('inference_mode'), phase_input=pm.get('phase_input'), seed_mode=md.get('seed_mode'),
            ready=md.get('ready'), track_sha256=(md.get('config_metadata') or {}).get('track_sha256'),
            artifact_identity=str(md.get('artifact_identity'))[:23])
want = dict(plugin=PLUGIN, plugin_version=f'1-{a.mode}', inference_mode=a.mode, phase_input='events',
            seed_mode='sample_seed', ready=True, track_sha256=track_sha)
bad = {k: (seen[k], v) for k, v in want.items() if seen[k] != v}
allowed = [x for x in a.allowed_ids.split(',') if x]
if seen['policy_id'] not in allowed:
    bad['policy_id'] = (seen['policy_id'], allowed)
if a.policy_id and seen['policy_id'] != a.policy_id:
    bad['policy_id_pinned'] = (seen['policy_id'], a.policy_id)
if a.identity and seen['artifact_identity'] != a.identity:
    bad['artifact_identity_pinned'] = (seen['artifact_identity'], a.identity)
print('GREETING_OK' if not bad else 'GREETING_MISMATCH', a.port, json.dumps(seen, sort_keys=True),
      json.dumps(bad, sort_keys=True) if bad else '', flush=True)
if not bad:
    print(f'POLICY_ID={seen["policy_id"]} IDENTITY={seen["artifact_identity"]}', flush=True)
sys.exit(0 if not bad else 4)
