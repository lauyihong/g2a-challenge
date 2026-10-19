"""Localhost self-check of the stateful v3 server (2026-10-14): two concurrent connections, each running two short
synthetic trials (steps 0, 16, 32, 48, then a reset and again). Passes if every reply is valid and within bounds,
and for each connection the counters the server logged equal an independent replay of pi05_v3_phase.EpisodeHistory
over that connection's own logged requests and returned actions (so the counters start at [-1, -1] after each
reset, follow only that connection's commands, and never mix between connections).
Synthetic observations only; not a public endpoint, not a closed-loop result.
"""
import sys
import json
import asyncio
import argparse
import pathlib
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, MAX_BYTES
from pi05_v3_phase import EpisodeHistory
from websockets.asyncio.client import connect

TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = np.asarray(TRACK['action_lower'], dtype='<f4'), np.asarray(TRACK['action_upper'], dtype='<f4')


def obs(step, rng):
    return dict(schema=TRACK['observation_schema'], step_index=step, sim_time_s=step / 10, task_variant=TRACK['variants'][0]['id'],
                instruction=TRACK['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                gripper_widths_m=np.full(2, .1, dtype='<f4'),
                images={k: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for k, hw in TRACK['cameras'].items()})


async def episode(port, name, seed):
    rng = np.random.default_rng(seed)
    async with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
        md = unpack(await ws.recv())
        base = dict(protocol='tower-infer-v1', session_id=f'check-{name}', policy_id=md['policy_id'])
        n = 0
        for trial in range(2):
            ident = dict(base, trial_id=f'check-{name}-trial-{trial}')
            n += 1
            await ws.send(pack(dict(ident, request_id=f'{name}-{n}', type='reset', seed=0)))
            assert unpack(await ws.recv())['type'] == 'reset_ack'
            for step in (0, 16, 32, 48):
                n += 1
                await ws.send(pack(dict(ident, request_id=f'{name}-{n}', type='infer', observation=obs(step, rng))))
                r = unpack(await asyncio.wait_for(ws.recv(), 600))
                assert r['type'] == 'infer_result', r
                a = r['actions']
                assert a.shape == (16, 16) and np.isfinite(a).all() and (a >= LO).all() and (a <= HI).all()
        return md


async def main(args):
    mds = await asyncio.gather(episode(args.port, 'a', 1), episode(args.port, 'b', 2))
    q = np.load(B / 'comparison/runs' / args.run / 'pi_normalization.npz')
    conns = {}
    for line in pathlib.Path(args.obslog).read_text().splitlines():
        r = json.loads(line)
        conns.setdefault(r['conn'], []).append(r)
    mine = [rs for rs in conns.values() if any(x.get('type') == 'reset' and str(x.get('trial_id', '')).startswith('check-') for x in rs)][-2:]
    ok, courses = len(mine) == 2, []
    for rs in mine:
        h, logged, expected = EpisodeHistory(q['action_scale'], 'events'), [], []
        for x in rs:
            if x['type'] == 'reset':
                h.reset()
            elif x['type'] == 'infer':
                h.sync(x['step_index'])
                expected.append(h.features().tolist())
            elif x['type'] == 'result':
                logged.append(x['phase_features'])
                h.returned(np.asarray(x['actions'], dtype=np.float32))
        courses.append(logged)
        ok &= len(logged) == 8 and logged[0] == [-1.0, -1.0] and logged[4] == [-1.0, -1.0]
        ok &= bool(np.allclose(np.array(logged), np.array(expected), atol=1e-4))
    result = dict(scope='localhost stateful self-check with synthetic observations; not a public endpoint', policy_id=mds[0]['policy_id'],
                  plugin=mds[0].get('plugin'), plugin_version=mds[0].get('plugin_version'), seed_mode=mds[0].get('seed_mode'),
                  counters_logged=courses, passed=bool(ok))
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2))
    print('EPISODE_CHECK', json.dumps(result), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--obslog', required=True)
    ap.add_argument('--output', required=True)
    asyncio.run(main(ap.parse_args()))
