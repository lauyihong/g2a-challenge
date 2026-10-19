"""Serve one pi0.5 checkpoint on localhost with the tower-infer-v1 protocol, for local evaluation only.

Reuses the frozen adapter's request handling, seed stream, image path and action bounding unchanged;
only the predictor object differs. Never exposed publicly and not a deployment of any candidate.
"""
import sys
import json
import asyncio
import argparse
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
sys.path.insert(0, str(B))
sys.path.insert(0, str(H))
import numpy as np
import tower_current_adapter as A
from pi05_v2_policy import V2Predictor, jax


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', default='best')
    ap.add_argument('--port', type=int, required=True)
    args = ap.parse_args()
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    c = A.Candidate.__new__(A.Candidate)  # skip __init__: it would load the frozen public candidate
    c.kind, c.track = 'pi05', track
    c.manifest = dict(policy_id=f'{args.run}.{args.checkpoint}', artifact_identity='local-evaluation-only', track_sha256=A.sha(track_path))
    c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
    c.predictor, c.jax = V2Predictor(args.run, args.checkpoint), jax
    c.norm = c.predictor.norm
    from websockets.asyncio.server import serve
    async with serve(A.handler_factory(c), '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, c.manifest['policy_id'], flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
