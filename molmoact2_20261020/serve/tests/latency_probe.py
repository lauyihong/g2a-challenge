"""Localhost latency and determinism probe for serve_molmo.py (synthetic observations; not a closed-loop result).

Connection 1: reset(seed) and N infer requests at step_index 0, 16, 32, ... with fixed random images. Records the round trip
and the server's own server_timing.infer_ms.
Connection 2: the same observations and seed again; the actions must be bit-identical (same seed stream).
Connection 3: the same observations with seed+1; the actions must differ.
The actions of the three connections are saved next to --output (<output>.actions.npz) for cross-run comparisons.
"""
import sys
sys.dont_write_bytecode = True
import json
import time
import asyncio
import argparse
import pathlib
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
saved = list(sys.path)
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, sample_seed, MAX_BYTES   # noqa: E402
sys.path[:] = saved
from websockets.asyncio.client import connect                    # noqa: E402

TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = (np.asarray(TRACK[k], dtype='<f4') for k in ('action_lower', 'action_upper'))


def observations(n):
    rng = np.random.default_rng(20261020)
    out = []
    for i in range(n):
        q = np.zeros((2, 7), dtype='<f4')
        q[1] = rng.uniform(-0.3, 0.3, 7).astype('<f4')
        out.append(dict(schema=TRACK['observation_schema'], step_index=16 * i, sim_time_s=1.6 * i,
                        task_variant=TRACK['variants'][0]['id'], instruction=TRACK['variants'][0]['instruction'],
                        joint_positions=q, gripper_widths_m=np.array([.1, .06], dtype='<f4'),
                        images={k: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for k, hw in TRACK['cameras'].items()}))
    return out


async def episode(port, name, seed, obs):
    async with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
        md = unpack(await asyncio.wait_for(ws.recv(), 30))
        ident = dict(protocol='tower-infer-v1', session_id=f'latency-{name}', policy_id=md['policy_id'], trial_id=f'latency-{name}-0')
        await ws.send(pack(dict(ident, request_id=f'{name}-reset', type='reset', seed=seed)))
        assert unpack(await asyncio.wait_for(ws.recv(), 30))['type'] == 'reset_ack'
        acts, rtt, server_ms = [], [], []
        for i, o in enumerate(obs):
            t = time.monotonic()
            await ws.send(pack(dict(ident, request_id=f'{name}-{i}', type='infer', observation=o)))
            r = unpack(await asyncio.wait_for(ws.recv(), 600))
            rtt.append((time.monotonic() - t) * 1000)
            assert r['type'] == 'infer_result', r
            assert r['sample_index'] == i and r['sample_seed'] == sample_seed(seed, i)
            a = r['actions']
            assert a.shape == (16, 16) and a.dtype.str == '<f4' and np.isfinite(a).all() and (a >= LO).all() and (a <= HI).all()
            acts.append(a)
            server_ms.append(r['server_timing']['infer_ms'])
        return md, np.stack(acts), rtt, server_ms


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(n=len(x), median=round(float(np.median(x)), 1), p95=round(float(np.percentile(x, 95)), 1),
                max=round(float(x.max()), 1), min=round(float(x.min()), 1))


async def main(args):
    obs = observations(args.n)
    md, a1, rtt1, ms1 = await episode(args.port, 'a', args.seed, obs)
    _, a2, rtt2, ms2 = await episode(args.port, 'b', args.seed, obs)
    _, a3, _, _ = await episode(args.port, 'c', args.seed + 1, obs)
    same = bool(np.array_equal(a1, a2))
    diff_other_seed = float(np.abs(a1 - a3).max())
    result = dict(scope='localhost latency/determinism probe with synthetic observations; not a closed-loop result',
                  policy_id=md['policy_id'], plugin=md['plugin'], plugin_version=md['plugin_version'], seed_mode=md['seed_mode'],
                  inference_mode=md['policy_metadata'].get('inference_mode'), serve_dtype=md['policy_metadata'].get('serve_dtype'),
                  artifact_identity=md['artifact_identity'], requests_per_connection=args.n,
                  server_infer_ms=stats(ms1 + ms2), rtt_ms=stats(rtt1 + rtt2),
                  same_seed_bit_identical=same, other_seed_max_abs_diff=diff_other_seed,
                  left_arm_constant_on_wire=bool((a1[:, :, :8] == a1[0, 0, :8]).all()),
                  back_arm_range=[float(a1[:, :, 8:15].min()), float(a1[:, :, 8:15].max())],
                  back_gripper_range=[float(a1[:, :, 15].min()), float(a1[:, :, 15].max())],
                  passed=bool(same and diff_other_seed > 0))
    np.savez(pathlib.Path(args.output).with_suffix('.actions.npz'), seed_a=a1, seed_a_repeat=a2, seed_b=a3)
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2))
    print('LATENCY_PROBE', json.dumps(result), flush=True)
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    asyncio.run(main(ap.parse_args()))
