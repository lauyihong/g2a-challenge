"""[v6] Qualification-like probe of an all-ten RAX-AM dispatcher (copied from v5/all10am/probe_all10am.py): for every variant of the all-ten track, connect with X-Tower-Task-Variant,
check the metadata identity against the frozen manifest of BUILD, then run two fresh resets with one synthetic zero-image inference each (as the official check does). Prints one line per variant, then ALL_PASS / SOME_FAILED.
--concurrency N runs the variants through N slots at once (start them together, each its own connection). Default 1: one connection after another.
URL may be @FILE (the URL is read from the file, so it stays out of the process list and the logs). Exceptions never print the URL.
usage: probe_all10am.py URL|@FILE BUILD [--concurrency N] [--manifest PATH]"""
import argparse
import asyncio
import json
import pathlib
import time

import msgpack
import numpy as np
from websockets.asyncio.client import connect

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('url')
ap.add_argument('build')
ap.add_argument('--concurrency', type=int, default=1)
ap.add_argument('--manifest', default=None)
args = ap.parse_args()
URL = pathlib.Path(args.url[1:]).read_text().strip() if args.url.startswith('@') else args.url
track = json.loads((HERE / 'official_track_all10_30hz.json').read_text())
manifest = json.loads(pathlib.Path(args.manifest or HERE / 'serve' / f'rax-am-all10-{args.build}_manifest.json').read_text())


def pack(value):
    def ext(a):
        a = np.ascontiguousarray(a)
        return msgpack.ExtType(42, msgpack.packb([a.dtype.str, list(a.shape), a.tobytes()], use_bin_type=True))
    return msgpack.packb(value, default=ext, use_bin_type=True)


def unpack(data):
    def ext(code, raw):
        dtype, shape, blob = msgpack.unpackb(raw, raw=False)
        return np.frombuffer(blob, dtype=dtype).reshape(shape).copy()
    return msgpack.unpackb(data, raw=False, ext_hook=ext, strict_map_key=False)


async def probe(v):
    t0 = time.monotonic()
    async with connect(URL, additional_headers={'X-Tower-Task-Variant': v['id']}, compression=None,
                       max_size=64 * 2**20, open_timeout=15) as ws:
        md = unpack(await asyncio.wait_for(ws.recv(), 10))
        assert md['policy_id'] == manifest['policy_id'], 'policy_id'
        assert md['artifact_identity'] == manifest['artifact_identity'], 'identity'
        assert md.get('plugin_version') == manifest['plugin_version'], 'plugin_version'
        base = dict(protocol='tower-infer-v1', session_id='local-probe-' + v['id'], policy_id=md['policy_id'])
        obs = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=v['id'],
                   instruction=v['instruction'], joint_positions=np.zeros((2, 7), '<f4'),
                   gripper_widths_m=np.full(2, .05, '<f4'),
                   images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
        lat = []
        for i in range(2):
            await ws.send(pack(dict(base, trial_id=f't{i}', request_id=f'r{i}', type='reset', seed=42)))
            ack = unpack(await asyncio.wait_for(ws.recv(), 60))
            assert ack.get('type') == 'reset_ack', f'reset: {ack.get("type")} {ack.get("error", "")}'
            t = time.monotonic()
            await ws.send(pack(dict(base, trial_id=f't{i}', request_id=f'i{i}', type='infer', observation=obs)))
            rep = unpack(await asyncio.wait_for(ws.recv(), 180))
            lat.append(round(time.monotonic() - t, 2))
            assert rep.get('type') == 'infer_result', f'infer: {rep.get("type")} {rep.get("error", "")}'
            assert rep.get('policy_id') == manifest['policy_id'], 'echoed policy_id'
            a = rep['actions']
            assert a.dtype.str == '<f4' and a.shape[1] == 16 and 1 <= a.shape[0] <= 16 and np.isfinite(a).all(), 'actions'
            assert abs(rep['dt_s'] - track['action_dt_s']) < 1e-12, 'dt_s'
    return f'PASS {v["id"]:32s} infer_s={lat} total_s={time.monotonic() - t0:.1f} plugin={md.get("plugin")}'


async def one(v, slots):
    async with slots:
        try:
            line = await probe(v)
            print(line, flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            print(f'FAIL {v["id"]:32s} {type(e).__name__}: {str(e)[:160]}', flush=True)
            return False


async def main():
    slots = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(v, slots) for v in track['variants']])
    print(f'PROBED {sum(res)}/{len(res)} concurrency={args.concurrency} wall_s={time.monotonic() - t0:.2f}', flush=True)
    print('ALL_PASS' if all(res) and len(res) == 10 else 'SOME_FAILED')


asyncio.run(main())
