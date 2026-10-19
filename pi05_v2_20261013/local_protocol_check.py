"""tower-infer-v1 self-check of a locally served checkpoint: greeting, reset, repeatable inference, bounds, reset-required rule.

Synthetic observations only (same as deployment/task32_20261012/public_probe.py); localhost, no public route.
"""
import sys
import json
import time
import asyncio
import argparse
import pathlib
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, sample_seed, MAX_BYTES
from websockets.asyncio.client import connect

TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())


async def run(args):
    url = f'ws://127.0.0.1:{args.port}'
    obs = dict(schema=TRACK['observation_schema'], step_index=0, sim_time_s=0., task_variant=TRACK['variants'][0]['id'],
               instruction=TRACK['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
               gripper_widths_m=np.full(2, .05, dtype='<f4'), images={k: np.zeros((*hw, 3), np.uint8) for k, hw in TRACK['cameras'].items()})
    lo, hi = np.asarray(TRACK['action_lower'], dtype='<f4'), np.asarray(TRACK['action_upper'], dtype='<f4')
    async with connect(url, compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
        md = unpack(await asyncio.wait_for(ws.recv(), 30))
        assert md['protocol'] == 'tower-infer-v1' and md['type'] == 'metadata' and md['ready'] is True
        base = dict(protocol='tower-infer-v1', session_id='local-check', policy_id=md['policy_id'])
        actions, latency = [], []
        for i in range(2):
            ident = dict(base, trial_id=f'trial-{i}', request_id=f'reset-{i}')
            await ws.send(pack(dict(ident, type='reset', seed=42)))
            ack = unpack(await asyncio.wait_for(ws.recv(), 30))
            assert ack['type'] == 'reset_ack' and ack['next_sample_index'] == 0
            ident = dict(base, trial_id=f'trial-{i}', request_id=f'infer-{i}')
            tic = time.monotonic()
            await ws.send(pack(dict(ident, type='infer', observation=obs)))
            reply = unpack(await asyncio.wait_for(ws.recv(), 600))
            latency.append((time.monotonic() - tic) * 1000)
            assert reply['type'] == 'infer_result' and all(reply[k] == v for k, v in ident.items())
            a = reply['actions']
            assert a.shape == (16, 16) and a.dtype.str == '<f4' and np.isfinite(a).all() and (a >= lo).all() and (a <= hi).all()
            assert reply['sample_index'] == 0 and reply['sample_seed'] == sample_seed(42, 0) and reply['dt_s'] == .1
            actions.append(a)
        np.testing.assert_array_equal(actions[0], actions[1])
    async with connect(url, compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:  # inference before reset must be refused
        md2 = unpack(await asyncio.wait_for(ws.recv(), 30))
        await ws.send(pack(dict(base, trial_id='no-reset', request_id='infer-x', type='infer', observation=obs)))
        err = unpack(await asyncio.wait_for(ws.recv(), 30))
        assert err['type'] == 'error' and err['error']['code'] == 'reset_required'
    result = dict(scope='localhost protocol self-check with synthetic observations; not a public endpoint and not a closed-loop result', policy_id=md['policy_id'],
                  greeting_stable=bool(md == md2), action_shape=[16, 16], repeated_reset_equal=True, within_published_bounds=True,
                  reset_required_enforced=True, inference_rtt_ms=latency, passed=True)
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2))
    print('PROTOCOL_CHECK', json.dumps(result), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--output', required=True)
    asyncio.run(run(ap.parse_args()))
