"""Send the same real observations to one tower-infer-v1 server and save its replies (equivalence check), 2026-10-15.

usage: python equiv_client.py WS_URL FRAMES.npz OUT.json
Per episode: one connection, metadata, reset (seed 0, as the official fixed seed), then one infer per recorded step
(step_index 0, 16, 32, 48 with the matching sim time). The returned action chunks are saved with the metadata
greeting so two servers (Aliyun g42h and its US copy) can be compared exactly. 8 requests per run.
"""
import sys
import json
import asyncio
import numpy as np
import msgpack
from websockets.asyncio.client import connect

INSTRUCTION = 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.'


def pack(value):
    def ext(a):
        a = np.ascontiguousarray(a)
        return msgpack.ExtType(42, msgpack.packb([a.dtype.str, list(a.shape), a.tobytes()], use_bin_type=True))
    return msgpack.packb(value, default=ext, use_bin_type=True)


def unpack(data):
    def ext(code, raw):
        dtype, shape, blob = msgpack.unpackb(raw, raw=False)
        return np.frombuffer(blob, dtype=dtype).reshape(shape).copy()
    return msgpack.unpackb(data, raw=False, ext_hook=ext)


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v


async def run(url, frames, out):
    F = np.load(frames)
    result = {'url_kind': 'local' if url.startswith('ws://127.') else 'public', 'episodes': []}
    for e, ep in enumerate(F['episodes']):
        async with connect(url, compression=None, max_size=64 * 1024 * 1024, ping_timeout=None, open_timeout=20,
                           additional_headers={'X-Tower-Task-Variant': 'task3-2_vertical_stacking_2'}) as ws:
            md = unpack(await asyncio.wait_for(ws.recv(), 10))
            base = {'protocol': 'tower-infer-v1', 'session_id': f'equiv-{e}', 'policy_id': md['policy_id']}
            ident = dict(base, trial_id=f'equiv-{e}', request_id='reset')
            await ws.send(pack(dict(ident, type='reset', seed=0)))
            ack = unpack(await asyncio.wait_for(ws.recv(), 30))
            assert ack['type'] == 'reset_ack', ack
            rows = []
            for j, step in enumerate(F['steps']):
                obs = {'schema': 'tower-challenge-observation-v1', 'step_index': int(step), 'sim_time_s': float(step) / 10,
                       'task_variant': 'task3-2_vertical_stacking_2', 'instruction': INSTRUCTION,
                       'joint_positions': F['joints'][e, j].astype('<f4'), 'gripper_widths_m': F['grippers'][e, j].astype('<f4'),
                       'images': {str(c): F['images'][e, j, k] for k, c in enumerate(F['cams'])}}
                await ws.send(pack(dict(base, trial_id=f'equiv-{e}', request_id=f'infer-{j}', type='infer', observation=obs)))
                reply = unpack(await asyncio.wait_for(ws.recv(), 180))
                assert reply.get('type') == 'infer_result', reply.get('type')
                rows.append({'step': int(step), 'actions': reply['actions'].astype(float).tolist(),
                             'sample_seed': reply.get('sample_seed'), 'sample_index': reply.get('sample_index')})
            greeting = {k: plain(v) for k, v in md.items() if k not in ('observation_spec', 'action_spec')}
            result['episodes'].append({'episode': str(ep), 'greeting': greeting, 'ack': plain(ack), 'replies': rows})
    open(out, 'w').write(json.dumps(result))
    print('EQUIV_SAVED', out, len(result['episodes']), 'episodes')


asyncio.run(run(sys.argv[1], sys.argv[2], sys.argv[3]))
