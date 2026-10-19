"""Public-URL tests that mimic the official evaluation worker (tower-infer-v1, Task3-2, 10 Hz), 2026-10-15.

usage: python endurance_client.py URL_FILE FRAMES.npz OUT.json MODE [CONNECTIONS] [STEPS] [PAUSE_S]
  MODE qualify   : one connection, metadata within 10 s, two fresh resets (seed 0) each followed by one infer with
                   all-zero images and in-bound joints (what Check endpoint does)
  MODE endurance : CONNECTIONS concurrent connections, each reset seed 0 then STEPS infers with real 480x640 frames
                   (cycled), step_index += 16, PAUSE_S seconds between steps to stand in for simulation time
The URL is read from URL_FILE and never printed or written to OUT.json.
"""
import sys
import json
import time
import asyncio
import numpy as np
import msgpack
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

INSTRUCTION = 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.'
HEADERS = {'X-Tower-Task-Variant': 'task3-2_vertical_stacking_2'}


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


def observation(F, k, step, zero=False):
    e, j = divmod(k % (F['images'].shape[0] * F['images'].shape[1]), F['images'].shape[1])
    images = {str(c): (np.zeros((480, 640, 3), np.uint8) if zero else F['images'][e, j, i]) for i, c in enumerate(F['cams'])}
    return {'schema': 'tower-challenge-observation-v1', 'step_index': step, 'sim_time_s': step / 10,
            'task_variant': 'task3-2_vertical_stacking_2', 'instruction': INSTRUCTION,
            'joint_positions': F['joints'][e, j].astype('<f4'), 'gripper_widths_m': F['grippers'][e, j].astype('<f4'),
            'images': images}


async def episode(url, F, n, steps, pause, zero=False, resets=1):
    t_open = time.time()
    rec = {'conn': n, 'rtt_s': [], 'completed_steps': 0, 'error': None, 'close_code': None}
    try:
        async with connect(url, compression=None, max_size=64 * 1024 * 1024, ping_timeout=None, open_timeout=20,
                           additional_headers=HEADERS) as ws:
            t0 = time.time()
            md = unpack(await asyncio.wait_for(ws.recv(), 10))
            rec['metadata_s'] = round(time.time() - t0, 3)
            rec['connect_s'] = round(t0 - t_open, 3)
            rec['policy_id'], rec['identity'] = md['policy_id'], md['artifact_identity'][:23]
            base = {'protocol': 'tower-infer-v1', 'session_id': f'endurance-{n}', 'policy_id': md['policy_id']}
            for r in range(resets):
                await ws.send(pack(dict(base, trial_id=f'endurance-{n}-{r}', request_id=f'reset-{r}', type='reset', seed=0)))
                ack = unpack(await asyncio.wait_for(ws.recv(), 30))
                assert ack['type'] == 'reset_ack', ack
                for s in range(steps):
                    step = 16 * s
                    msg = pack(dict(base, trial_id=f'endurance-{n}-{r}', request_id=f'infer-{r}-{s}', type='infer',
                                    observation=observation(F, n + s, step, zero)))
                    t1 = time.time()
                    await ws.send(msg)
                    reply = unpack(await asyncio.wait_for(ws.recv(), 180))
                    rec['rtt_s'].append(round(time.time() - t1, 3))
                    assert reply.get('type') == 'infer_result', reply.get('type')
                    a = reply['actions']
                    assert a.shape == (16, 16) and a.dtype.str == '<f4' and np.isfinite(a).all()
                    rec['completed_steps'] += 1
                    if pause and s < steps - 1:
                        await asyncio.sleep(pause)
    except ConnectionClosed as exc:
        rec['error'] = f'ConnectionClosed: {exc}'
        rec['close_code'] = getattr(exc.rcvd, 'code', None) if getattr(exc, 'rcvd', None) else None
    except Exception as exc:
        rec['error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
    rec['seconds'] = round(time.time() - t_open, 1)
    r = rec['rtt_s']
    if r:
        q = sorted(r)
        rec['rtt_summary'] = {'median': q[len(q) // 2], 'p90': q[int(0.9 * (len(q) - 1))], 'max': q[-1], 'mean': round(sum(r) / len(r), 3)}
    rec['ok'] = rec['error'] is None
    return rec


async def main():
    url = open(sys.argv[1]).read().strip()
    F = np.load(sys.argv[2])
    out, mode = sys.argv[3], sys.argv[4]
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if mode == 'qualify':
        recs = [await episode(url, F, 0, 1, 0, zero=True, resets=2)]
    else:
        conns, steps, pause = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
        recs = await asyncio.gather(*(episode(url, F, n, steps, pause) for n in range(conns)))
    result = {'mode': mode, 'started_utc': started, 'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'all_ok': all(r['ok'] for r in recs), 'connections': recs}
    open(out, 'w').write(json.dumps(result, indent=1))
    print(json.dumps({'mode': mode, 'all_ok': result['all_ok'],
                      'per_connection': [{k: r.get(k) for k in ('conn', 'ok', 'completed_steps', 'seconds', 'metadata_s', 'rtt_summary', 'error', 'close_code')} for r in recs]}))


asyncio.run(main())
