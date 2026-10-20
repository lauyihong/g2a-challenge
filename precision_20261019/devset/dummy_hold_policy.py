"""SMOKE-TEST ONLY tower-infer-v1 endpoint: answers every infer with a chunk that holds the observed joint state.

Not a policy and never a score: it exists only to prove the run_dev_v007.py -> closed_loop_v007.py path end to end
without a model endpoint. Listens on 127.0.0.1 only, uses the frozen reference protocol (pack/unpack/sample_seed) and
clips to the track's action bounds. Exits after --max-sessions sessions have closed.

usage: python -I dummy_hold_policy.py --port 18990 --policy-id devset-smoke-dummy-hold-v0 [--chunk 10]
"""
import argparse
import json
import pathlib
import sys

PROTO = pathlib.Path('/root/autodl-tmp/tower_sim/reference/protocol')
sys.path.insert(0, str(PROTO))
import numpy as np  # noqa: E402
from tower_protocol import MAX_BYTES, pack, sample_seed, unpack  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--policy-id', required=True)
ap.add_argument('--chunk', type=int, default=10)
ap.add_argument('--max-sessions', type=int, default=1)
args = ap.parse_args()
track = json.loads((PROTO / 'task3-2_track_10hz.json').read_text())
lower, upper = np.array(track['action_lower'], np.float64), np.array(track['action_upper'], np.float64)
done = {'sessions': 0}


def handler(ws):
    ws.send(pack({'type': 'metadata', 'protocol': 'tower-infer-v1', 'policy_id': args.policy_id,
                  'note': 'smoke-test dummy hold endpoint, not a policy'}))
    seed, idx = 0, 0
    try:
        for raw in ws:
            m = unpack(raw)
            if m['type'] == 'reset':
                seed, idx = int(m['seed']), 0
                ws.send(pack({'type': 'reset_ack', 'request_id': m['request_id'], 'session_id': m.get('session_id')}))
            elif m['type'] == 'infer':
                o = m['observation']
                jp = np.asarray(o['joint_positions'], np.float64)
                gw = np.asarray(o['gripper_widths_m'], np.float64)
                hold = np.clip(np.r_[jp[0], gw[0], jp[1], gw[1]], lower, upper)
                ws.send(pack({'type': 'infer_result', 'request_id': m['request_id'], 'session_id': m.get('session_id'),
                              'sample_index': idx, 'sample_seed': sample_seed(seed, idx), 'dt_s': 0.1,
                              'actions': np.repeat(hold[None], args.chunk, 0).astype(np.float32)}))
                idx += 1
    finally:
        done['sessions'] += 1
        print('SESSION_CLOSED', done['sessions'], 'requests', idx, flush=True)
        if done['sessions'] >= args.max_sessions:
            server.shutdown()


with serve(handler, '127.0.0.1', args.port, max_size=MAX_BYTES) as server:  # websockets 12 sync server: no keepalive pings
    print('LISTENING', args.port, args.policy_id, flush=True)
    server.serve_forever()
print('EXIT', flush=True)
