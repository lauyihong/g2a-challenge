"""Serve one round-3 configuration on localhost with tower-infer-v1, for local evaluation only (2026-10-14).

Model: any v2/v3 run checkpoint (V3Predictor). Per-connection episode history, optional phase counters (if the
run was trained with them) and optional release-while-moving rejection (pi05_v3_candidate). Never exposed
publicly and not a deployment of any candidate.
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
import tower_current_adapter as A
from pi05_v3_policy import V3Predictor, jax
from pi05_v3_candidate import V3Candidate, connection_handler


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', default='best')
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--selection', choices=['none', 'reject', 'medoid', 'mean'], default='none')
    ap.add_argument('--samples', type=int, default=1)
    ap.add_argument('--done-hold', type=int, default=0, help='hold the last command this many steps after the second release (0 = off)')
    args = ap.parse_args()
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    audit = json.loads((B / 'evaluation/pi05_v3_20261014/phase_audit.json').read_text())
    threshold = audit['release_motion_rad_per_step']['threshold'] if args.selection == 'reject' else None
    predictor = V3Predictor(args.run, args.checkpoint)
    policy_id = (f'{args.run}.{args.checkpoint}' + (f'.{args.selection}{args.samples}' if args.selection != 'none' else '')
                 + (f'.hold{args.done_hold}' if args.done_hold else ''))
    manifest = dict(policy_id=policy_id, artifact_identity='local-evaluation-only', track_sha256=A.sha(track_path))
    shared = V3Candidate(track, manifest, predictor, jax, args.samples, args.selection, threshold, done_hold=args.done_hold or None)
    print('CONFIG', json.dumps(dict(policy_id=policy_id, phase_input=predictor.phase_input, state_mode=predictor.state_mode,
                                    selection=args.selection, samples=args.samples, reject_threshold=threshold, done_hold=args.done_hold)), flush=True)
    handle = connection_handler(shared, on_close=lambda c: print('CONNECTION_STATS', c.summary(), flush=True))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, policy_id, flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
