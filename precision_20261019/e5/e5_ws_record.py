"""Record a running serve_v6 endpoint's replies to a fixed static sequence (2026-10-19). Localhost only.

One connection, one reset (seed --seed), then infer requests for frames --steps of validation demonstration
--episode-index (official orientation, see e5_common). Saves the returned actions, sample seeds and the greeting
metadata, so e5_equivalence.py can compare them bit for bit with in-process serve_v4 / serve_v6 candidates.
Not a closed-loop result.
"""
import sys
sys.dont_write_bytecode = True
import json
import asyncio
import argparse
import pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e5_common as C
sys.path.insert(0, str(C.B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, MAX_BYTES
from websockets.asyncio.client import connect


async def main(a):
    track = json.loads(C.TRACK_PATH.read_text())
    episode = C.split()['validation'][a.episode_index]
    steps = [int(s) for s in a.steps.split(',')]
    obs = C.load_val_observations(episode, steps)
    acts, seeds = [], []
    async with connect(f'ws://127.0.0.1:{a.port}', compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
        md = unpack(await asyncio.wait_for(ws.recv(), 30))
        base = dict(protocol='tower-infer-v1', session_id='e5-record', policy_id=md['policy_id'], trial_id='e5-record-trial')
        await ws.send(pack(dict(base, request_id='rec-reset', type='reset', seed=a.seed)))
        assert unpack(await asyncio.wait_for(ws.recv(), 30))['type'] == 'reset_ack'
        for k, o in enumerate(obs):
            await ws.send(pack(dict(base, request_id=f'rec-{k}', type='infer', observation=C.tower_obs(track, o))))
            r = unpack(await asyncio.wait_for(ws.recv(), 600))
            assert r['type'] == 'infer_result', r
            a_ = np.asarray(r['actions'])
            assert a_.shape == (16, 16) and a_.dtype.str == '<f4'
            acts.append(a_)
            seeds.append(int(r['sample_seed']))
    out = pathlib.Path(a.output)
    np.savez(out, actions=np.stack(acts), sample_seeds=np.array(seeds, dtype=np.uint64), steps=np.array(steps), episode=episode,
             seed=a.seed, metadata=json.dumps(md, default=str, sort_keys=True))
    print('WS_RECORDED', out, md.get('plugin'), md.get('plugin_version'), md.get('seed_mode'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--episode-index', type=int, default=0)
    ap.add_argument('--steps', default='0,16,32,48,64,80,96,112')
    ap.add_argument('--seed', type=int, default=7)
    asyncio.run(main(ap.parse_args()))
