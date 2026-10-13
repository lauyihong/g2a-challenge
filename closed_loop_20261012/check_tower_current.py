"""Real-data local wire tests and a paired prompt/bounds diagnostic; never submits."""
import argparse
import asyncio
import copy
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import msgpack
import numpy as np
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from tower_current_adapter import (C, ROOT, HERE, IDENTITY, MAX_BYTES, PROTOCOL, Candidate,
                                   freeze, handler_factory, sample_seed, sha, write)
from comparison_metrics import metrics

OLD_PROMPT = 'Transfer 2 aligned single blocks onto the destination foundation, keeping their centers vertically aligned.'


def wire_pack(value):
    # Separate client implementation of the published ExtType-42 codec.
    def default(a):
        assert isinstance(a, np.ndarray)
        a = np.ascontiguousarray(a)
        return msgpack.ExtType(42, msgpack.packb([a.dtype.str, list(a.shape), a.tobytes()], use_bin_type=True))
    return msgpack.packb(value, default=default, use_bin_type=True)


def wire_unpack(data):
    assert isinstance(data, bytes)
    def ext(code, blob):
        assert code == 42
        dtype, shape, raw = msgpack.unpackb(blob, raw=False)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    return msgpack.unpackb(data, raw=False, ext_hook=ext)


def expected_seed(base, index):
    return int.from_bytes(hashlib.sha256(b'tower-seed-stream-v1\0' +
                         int(base).to_bytes(4, 'big') + int(index).to_bytes(8, 'big')).digest()[:8], 'big')


def fixtures(track, per_episode=16):
    protocol = json.loads((C / 'data_protocol.json').read_text())
    lifters = [np.load(p, mmap_mode='r')[:, 16:] for p in sorted((C / 'prepared').glob('*/state.npy'))]
    assert len(lifters) == 55 and all(np.all(x == 0) for x in lifters)
    audit = dict(episodes=55, states=sum(map(len, lifters)), lifter_min=[0., 0.], lifter_max=[0., 0.],
                 state_mapping_exact=True, rgb_resize_matches_cache=True, fixtures=[])
    observations, target, states = [], [], []
    for episode in protocol['split']['validation']:
        folder = C / 'prepared' / episode
        state = np.load(folder / 'state.npy', mmap_mode='r')
        action = np.load(folder / 'actions.npy', mmap_mode='r')
        images = np.load(folder / 'images.npy', mmap_mode='r')
        indices = np.load(folder / 'source_indices.npy')
        frames = np.linspace(0, len(state) - 16, per_episode, dtype=int)
        source = next((C.parent / 'data').rglob(episode + '.hdf5'))
        with h5py.File(source) as f:
            for frame in frames:
                i = int(indices[frame])
                q = np.asarray(f['observations/qpos'][i], dtype='<f4')
                np.testing.assert_array_equal(q, state[frame, :16])
                rgb = {}
                for camera in track['cameras']:
                    blob = f['observations/images/' + camera][i]
                    rgb[camera] = np.asarray(Image.open(io.BytesIO(blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob))).convert('RGB'))
                for j, camera in enumerate(['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']):
                    resized = np.asarray(Image.fromarray(rgb[camera]).resize((224, 224), Image.Resampling.BILINEAR))
                    np.testing.assert_array_equal(resized, images[frame, j])
                observations.append(dict(schema=track['observation_schema'], step_index=int(frame), sim_time_s=float(frame / 10),
                    task_variant=track['variants'][0]['id'], instruction=track['variants'][0]['instruction'],
                    joint_positions=np.stack([q[:7], q[8:15]]), gripper_widths_m=q[[7, 15]], images=rgb))
                target.append(action[frame:frame + 16].copy())
                states.append(state[frame].copy())
                audit['fixtures'].append(dict(episode=episode, frame=int(frame), source_index=i))
    return observations, np.stack(target), np.stack(states), audit


class Client:
    def __init__(self, ws, metadata, session):
        self.ws, self.metadata, self.session = ws, metadata, session
        self.trial, self.counter, self.index, self.seed = '', 0, 0, None

    def request(self, kind, **extra):
        self.counter += 1
        return dict(protocol=PROTOCOL, type=kind, session_id=self.session, trial_id=self.trial,
                    request_id=f'{self.session}-{self.counter}', policy_id=self.metadata['policy_id'], **extra)

    async def send(self, request):
        start = time.perf_counter()
        await self.ws.send(wire_pack(request))
        reply = wire_unpack(await asyncio.wait_for(self.ws.recv(), 180))
        return reply, (time.perf_counter() - start) * 1000

    async def reset(self, trial, seed):
        self.trial, self.seed, self.index = trial, seed, 0
        req = self.request('reset', seed=seed)
        r, _ = await self.send(req)
        assert {k: r[k] for k in IDENTITY} == {k: req[k] for k in IDENTITY}
        assert r['type'] == 'reset_ack' and r['base_seed'] == seed and r['next_sample_index'] == 0
        assert r['seed_scheme'] == 'tower-seed-stream-v1'

    async def infer(self, obs, candidate):
        req = self.request('infer', observation=obs)
        r, elapsed = await self.send(req)
        assert r['type'] == 'infer_result', r
        assert {k: r[k] for k in IDENTITY} == {k: req[k] for k in IDENTITY}
        assert r['sample_index'] == self.index and r['base_seed'] == self.seed
        assert r['sample_seed'] == expected_seed(self.seed, self.index) == sample_seed(self.seed, self.index)
        assert r['seed_scheme'] == 'tower-seed-stream-v1'
        assert r['plugin'] == self.metadata['plugin'] and r['plugin_version'] == self.metadata['plugin_version']
        a = r['actions']
        assert a.dtype.str == '<f4' and a.shape == (16, 16) and np.isfinite(a).all()
        assert np.all(a >= candidate.lo) and np.all(a <= candidate.hi)
        assert r['dt_s'] == .1 and elapsed < 180000
        self.index += 1
        return r, elapsed


async def client(url, candidate, name):
    start = time.perf_counter()
    ws = await connect(url, compression=None, max_size=MAX_BYTES, ping_timeout=None)
    md = wire_unpack(await asyncio.wait_for(ws.recv(), 10))
    elapsed = (time.perf_counter() - start) * 1000
    assert md == candidate.metadata() and elapsed < 10000
    return Client(ws, md, name), elapsed


async def negatives(url, candidate, obs):
    cases = ['infer_before_reset', 'bad_seed_bool', 'bad_seed_negative', 'bad_seed_overflow',
             'duplicate_request', 'repeated_trial', 'session_switch', 'wrong_policy', 'wrong_protocol',
             'wrong_trial', 'bad_instruction', 'nan_state', 'wrong_state_shape', 'wrong_state_dtype',
             'missing_camera', 'wrong_camera_shape', 'wrong_camera_dtype', 'wrong_schema', 'wrong_variant',
             'bad_step', 'bad_time', 'unknown_type', 'text_frame', 'malformed_msgpack', 'unknown_extension']
    results = []
    for case in cases:
        c, _ = await client(url, candidate, 'negative-' + case)
        try:
            if case == 'infer_before_reset':
                c.trial = 'valid-trial-without-reset'
                req = c.request('infer', observation=obs)
            elif case.startswith('bad_seed_'):
                c.trial = 'trial'
                req = c.request('reset', seed={'bool': True, 'negative': -1, 'overflow': 2**32}[case[9:]])
            else:
                await c.reset('trial', 42)
                req = c.request('infer', observation=obs)
                if case == 'duplicate_request': req['request_id'] = c.session + '-1'
                elif case == 'repeated_trial': req = c.request('reset', seed=42)
                elif case == 'session_switch': req['session_id'] = 'different'
                elif case == 'wrong_policy': req['policy_id'] = 'different'
                elif case == 'wrong_protocol': req['protocol'] = 'tower-openpi-v1'
                elif case == 'wrong_trial': req['trial_id'] = 'different'
                elif case == 'unknown_type': req['type'] = 'unknown'
                elif case not in ['text_frame', 'malformed_msgpack', 'unknown_extension']:
                    o = dict(obs, images=dict(obs['images']))
                    req['observation'] = o
                    if case == 'bad_instruction': o['instruction'] = ''
                    elif case == 'nan_state': o['joint_positions'] = np.full((2, 7), np.nan, '<f4')
                    elif case == 'wrong_state_shape': o['joint_positions'] = np.zeros((2, 6), '<f4')
                    elif case == 'wrong_state_dtype': o['joint_positions'] = obs['joint_positions'].astype('<f8')
                    elif case == 'missing_camera': del o['images']['right_front_camera']
                    elif case == 'wrong_camera_shape': o['images']['left_back_camera'] = np.zeros((2, 2, 3), np.uint8)
                    elif case == 'wrong_camera_dtype': o['images']['left_back_camera'] = obs['images']['left_back_camera'].astype('<f4')
                    elif case == 'wrong_schema': o['schema'] = 'wrong'
                    elif case == 'wrong_variant': o['task_variant'] = 'task3-3'
                    elif case == 'bad_step': o['step_index'] = True
                    elif case == 'bad_time': o['sim_time_s'] = -1
            if case == 'text_frame': await c.ws.send('{}')
            elif case == 'malformed_msgpack': await c.ws.send(b'\xc1')
            elif case == 'unknown_extension': await c.ws.send(msgpack.packb({'bad': msgpack.ExtType(41, b'x')}, use_bin_type=True))
            else: await c.ws.send(wire_pack(req))
            r = wire_unpack(await asyncio.wait_for(c.ws.recv(), 10))
            assert r['type'] == 'error', (case, r)
            if case == 'infer_before_reset':
                assert r['error']['code'] == 'reset_required'
            await asyncio.wait_for(c.ws.wait_closed(), 10)
            assert c.ws.close_code == 1008, (case, c.ws.close_code)
            results.append(dict(case=case, code=r['error']['code'], close_code=1008, passed=True))
        finally:
            await c.ws.close()
    return results


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    trackpath = HERE / 'task3-2_track_10hz.json'
    track = json.loads(trackpath.read_text())
    manifest = freeze(args.kind, trackpath, args.output / 'candidate_manifest.json')
    observations, target, state, audit = fixtures(track)
    write(args.output / 'data_mapping_audit.json', audit)
    candidate = Candidate(args.kind, track, manifest)
    np.testing.assert_array_equal(candidate.prepare(observations[0]), state[0])
    base_seed = 42
    # Warm model before listening, exactly as deployment entry point does.
    candidate.infer(observations[0], expected_seed(base_seed, 0))
    if args.kind == 'act':
        np.testing.assert_array_equal(
            candidate.raw(observations[0], expected_seed(base_seed, 0)),
            candidate.raw(dict(observations[0], instruction=OLD_PROMPT), expected_seed(base_seed, 0)))
    rows, rawpred, boundedpred, oldpromptpred, latency = [], [], [], [], []
    async with serve(handler_factory(candidate), '127.0.0.1', 0, compression=None, max_size=MAX_BYTES, ping_timeout=None) as server:
        url = 'ws://127.0.0.1:' + str(server.sockets[0].getsockname()[1])
        a, ma = await client(url, candidate, 'connection-a')
        b, mb = await client(url, candidate, 'connection-b')
        await a.reset('a-first', base_seed)
        await b.reset('b-first', base_seed)
        ra, rb = await asyncio.gather(a.infer(observations[0], candidate), b.infer(observations[0], candidate))
        np.testing.assert_array_equal(ra[0]['actions'], rb[0]['actions'])
        await a.infer(observations[1], candidate)
        b_second, _ = await b.infer(observations[0], candidate)
        direct, _ = candidate.infer(observations[0], expected_seed(base_seed, 1))
        np.testing.assert_array_equal(b_second['actions'], direct)
        await a.reset('a-repeated-seed', base_seed)
        repeated, _ = await a.infer(observations[0], candidate)
        np.testing.assert_array_equal(repeated['actions'], ra[0]['actions'])
        await a.reset('a-new-seed', base_seed + 1)
        different, _ = await a.infer(observations[0], candidate)
        seed_delta = float(np.max(np.abs(different['actions'] - repeated['actions'])))
        assert (seed_delta > 0) if args.kind == 'pi05' else (seed_delta == 0)
        highbit_delta = None
        if args.kind == 'pi05':
            ss = expected_seed(base_seed, 0)
            alt, _ = candidate.infer(observations[0], ss ^ (1 << 40))
            highbit_delta = float(np.max(np.abs(alt - repeated['actions'])))
            assert highbit_delta > 0, 'High 32 bits must affect sampling'
        await a.ws.close()
        await b.ws.close()
        c, mc = await client(url, candidate, 'reconnected')
        await c.reset('reconnected-trial', base_seed)
        r, _ = await c.infer(observations[0], candidate)
        np.testing.assert_array_equal(r['actions'], repeated['actions'])
        # Same fixed reset seed in each episode, matching this release's policy_seed_mode.
        for i, (obs, item) in enumerate(zip(observations, audit['fixtures'])):
            if i % 16 == 0:
                await c.reset('episode-' + item['episode'], base_seed)
            index = i % 16
            r, elapsed = await c.infer(obs, candidate)
            raw = candidate.raw(obs, expected_seed(base_seed, index))
            bounded, clips = candidate.bounded(raw)
            np.testing.assert_array_equal(r['actions'], bounded)
            old = dict(obs, instruction=OLD_PROMPT)
            oldraw = raw.copy() if args.kind == 'act' else candidate.raw(old, expected_seed(base_seed, index))
            rawpred.append(raw)
            boundedpred.append(np.concatenate([bounded, raw[:, 16:]], axis=1))
            oldpromptpred.append(oldraw)
            latency.append(elapsed)
            rows.append(dict(**item, sample_index=index, sample_seed=expected_seed(base_seed, index), **clips))
        await c.ws.close()
        negative = await negatives(url, candidate, observations[0])
    rawpred, boundedpred, oldpromptpred = map(np.stack, [rawpred, boundedpred, oldpromptpred])
    episode = np.array([x['episode'] for x in audit['fixtures']])
    diagnostic = dict(windows=len(target), base_seed=base_seed, reset='each episode; index increases once per sampled window',
        scope='Open-loop 7x16 paired validation windows; no simulator and no success rate. Same 64-bit keys for old/new instruction.',
        old_instruction=OLD_PROMPT, official_instruction=track['variants'][0]['instruction'],
        old_prompt_raw=metrics(oldpromptpred, target, state, candidate.norm),
        official_prompt_raw=metrics(rawpred, target, state, candidate.norm),
        official_prompt_bounded=metrics(boundedpred, target, state, candidate.norm),
        prompt_max_action_difference=float(np.max(np.abs(oldpromptpred - rawpred))),
        clipped_values=int(np.count_nonzero(rawpred[:, :, :16] != boundedpred[:, :, :16])),
        total_values=int(rawpred[:, :, :16].size),
        clipped_by_dimension=np.count_nonzero(rawpred[:, :, :16] != boundedpred[:, :, :16], axis=(0, 1)).tolist(),
        max_clip_abs_by_dimension=np.max(np.abs(rawpred[:, :, :16] - boundedpred[:, :, :16]), axis=(0, 1)).tolist(),
        raw_min_by_dimension=rawpred[:, :, :16].min(axis=(0, 1)).tolist(),
        raw_max_by_dimension=rawpred[:, :, :16].max(axis=(0, 1)).tolist(),
        per_episode={e: {label: metrics(p[episode == e], target[episode == e], state[episode == e], candidate.norm)
                      for label, p in [('old_prompt_raw', oldpromptpred), ('official_prompt_raw', rawpred), ('official_prompt_bounded', boundedpred)]}
                      for e in np.unique(episode)})
    np.savez_compressed(args.output / 'predictions.npz', raw=rawpred, bounded=boundedpred, old_prompt=oldpromptpred,
                        target=target, state=state, episode=episode, frame=np.array([r['frame'] for r in rows]))
    np.savez(args.output / 'norms.npz', **candidate.norm)
    write(args.output / 'prompt_bounds_diagnostic.json', diagnostic)
    write(args.output / 'request_records.json', rows)
    write(args.output / 'metadata.json', candidate.metadata())
    result = dict(passed=True, kind=args.kind, protocol=PROTOCOL, scope='localhost only; no official qualification/evaluation',
        metadata_ms=[ma, mb, mc], messages=len(rows), output_shape=[16, 16], dt_s=.1,
        identity_echo=True, independent_codec=True, repeated_seed_reset_bitwise=True, concurrent_connections_isolated=True,
        reconnect_reproducible=True, wire_equals_direct_bounded_bitwise=True,
        different_base_seed_max_difference=seed_delta, high_seed_bits_max_difference=highbit_delta,
        bounds_passed=True, invalid_requests=negative,
        latency_ms=dict(p50=float(np.median(latency)), p95=float(np.quantile(latency, .95)), max=float(max(latency))),
        seconds=time.monotonic() - start, completed_utc=datetime.now(timezone.utc).isoformat())
    write(args.output / 'acceptance.json', result)
    # Source snapshot is part of delivered evidence, including the exact official helper.
    (args.output / 'code').mkdir()
    for path in manifest['sources']:
        f = Path(path)
        (args.output / 'code' / f.name).write_bytes(f.read_bytes())
    (args.output / 'track.json').write_bytes(trackpath.read_bytes())
    files = [dict(path=str(p.relative_to(args.output)), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(args.output.rglob('*')) if p.is_file()]
    write(args.output / 'delivery_manifest.json', dict(files=files))
    print('ACCEPTANCE_PASSED', json.dumps(result), flush=True)
    print('PROMPT_BOUNDS', json.dumps({k: diagnostic[k] for k in ['old_prompt_raw', 'official_prompt_raw', 'official_prompt_bounded', 'clipped_values', 'total_values']}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind', choices=['act', 'pi05'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    asyncio.run(run(ap.parse_args()))
