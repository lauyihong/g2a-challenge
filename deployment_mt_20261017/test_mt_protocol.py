"""tower-infer-v1 self-check of a locally served serve_mt.py, per task variant (adapted from
evaluation/pi05_v2_20261013/local_protocol_check.py). Localhost only; CPU only on this side; not a closed-loop result.

  * greeting: metadata ready, policy_id / artifact_identity / plugin / version equal the frozen manifest, observation_spec
    and action_spec equal the track's (tower_protocol), stable across connections;
  * every variant of the served track, synthetic inputs (all-zero images, in-bound joints, as the official endpoint
    check sends): two fresh resets with seed 42 -> reset_ack; infer -> [16,16] <f4, finite, within the track bounds,
    sample_index / sample_seed of tower-seed-stream-v1, dt_s 0.1, identity echoed; a second infer in the same trial
    -> sample_index 1; the two resets give identical chunks;
  * reset_required: infer before any reset is refused;
  * invalid task_variant: an official id the model was not trained on (task4-2), a made-up id, and every model variant
    the served track does not list -> error invalid_task_variant and the connection is closed (1008);
  * 9 concurrent sessions (8 workers + the check's own session) each reset + infer;
  * over the wire (G4): demonstration frames in the delivered orientation (mt_testlib.official_observation), reset with
    the reference base seed, infer -> must equal the trainer's clipped batch-1 chunk for sample_seed(base, 0) from
    test_mt_parity.py (wire_reference_<tag>.npz), for every reference window whose task the track serves.
"""
import sys
import json
import time
import asyncio
import argparse
import pathlib
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
sys.path.insert(0, str(HERE))
from tower_protocol import pack, unpack, sample_seed, MAX_BYTES, observation_spec, action_spec  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
import mt_testlib as L  # noqa: E402

MODEL_TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
               'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']


def opened(url):
    return connect(url, compression=None, max_size=MAX_BYTES, ping_timeout=None)


async def recv(ws, timeout=600):
    return unpack(await asyncio.wait_for(ws.recv(), timeout))


async def check_variant(url, track, variant, lo, hi):
    obs = L.synthetic_observation(track, variant)
    v = variant['id']
    async with opened(url) as ws:
        md = await recv(ws, 30)
        base = dict(protocol='tower-infer-v1', session_id=f'check-{v}', policy_id=md['policy_id'])
        first, rtt = [], []
        for i in range(2):
            trial = f'{v}-trial-{i}'
            await ws.send(pack(dict(base, trial_id=trial, request_id=f'{trial}-reset', type='reset', seed=42)))
            ack = await recv(ws, 30)
            assert ack['type'] == 'reset_ack' and ack['next_sample_index'] == 0 and ack['base_seed'] == 42, ack
            assert ack['seed_scheme'] == 'tower-seed-stream-v1'
            for k in range(2):
                ident = dict(base, trial_id=trial, request_id=f'{trial}-infer-{k}')
                tic = time.monotonic()
                await ws.send(pack(dict(ident, type='infer', observation=dict(obs, step_index=16 * k, sim_time_s=1.6 * k))))
                r = await recv(ws)
                rtt.append((time.monotonic() - tic) * 1000)
                assert r['type'] == 'infer_result', r
                assert all(r[x] == y for x, y in ident.items())
                a = r['actions']
                assert a.shape == (16, 16) and a.dtype.str == '<f4' and np.isfinite(a).all(), (a.shape, a.dtype)
                assert (a >= lo).all() and (a <= hi).all()
                assert r['sample_index'] == k and r['sample_seed'] == sample_seed(42, k) and r['dt_s'] == track['action_dt_s']
                assert r['plugin'] == md['plugin'] and r['plugin_version'] == md['plugin_version']
                if k == 0:
                    first.append(a)
    return dict(variant=v, repeated_reset_equal=bool(np.array_equal(first[0], first[1])), rtt_ms=[round(x, 1) for x in rtt],
                first_chunk_left_arm_mean=np.round(first[0][:, :7].mean(0), 4).tolist())


async def rejected(url, track, obs, md, tag, reset_first=True):
    """Returns (error code, close code) for one request on a fresh connection."""
    async with opened(url) as ws:
        await recv(ws, 30)
        base = dict(protocol='tower-infer-v1', session_id=f'reject-{tag}', policy_id=md['policy_id'], trial_id=f'reject-{tag}')
        if reset_first:
            await ws.send(pack(dict(base, request_id=f'{tag}-reset', type='reset', seed=42)))
            assert (await recv(ws, 30))['type'] == 'reset_ack'
        await ws.send(pack(dict(base, request_id=f'{tag}-infer', type='infer', observation=obs)))
        err = await recv(ws, 60)
        try:
            await asyncio.wait_for(ws.recv(), 30)
            closed = None
        except ConnectionClosed as exc:
            closed = exc.rcvd.code if exc.rcvd else None
    return (err.get('error') or {}).get('code'), err.get('type'), closed


async def concurrent(url, track, md, n=9):
    async def one(k):
        variant = track['variants'][k % len(track['variants'])]
        async with opened(url) as ws:
            await recv(ws, 60)
            base = dict(protocol='tower-infer-v1', session_id=f'conc-{k}', policy_id=md['policy_id'], trial_id=f'conc-{k}')
            await ws.send(pack(dict(base, request_id=f'conc-{k}-reset', type='reset', seed=100 + k)))
            assert (await recv(ws, 60))['type'] == 'reset_ack'
            await ws.send(pack(dict(base, request_id=f'conc-{k}-infer', type='infer', observation=L.synthetic_observation(track, variant))))
            r = await recv(ws)
            assert r['type'] == 'infer_result' and r['actions'].shape == (16, 16) and r['sample_seed'] == sample_seed(100 + k, 0)
            return r['server_timing']['infer_ms']
    tic = time.monotonic()
    ms = await asyncio.gather(*(one(k) for k in range(n)))
    return dict(sessions=n, all_ok=True, wall_s=round(time.monotonic() - tic, 2), server_infer_ms_max=round(max(ms), 1))


async def wire(url, track, md, ref_path):
    ref = np.load(ref_path)
    served = {v['id']: v['instruction'] for v in track['variants']}
    rows = []
    async with opened(url) as ws:
        await recv(ws, 30)
        base = dict(protocol='tower-infer-v1', session_id='wire-parity', policy_id=md['policy_id'])
        for n in range(len(ref['task'])):
            t, e, i, s = str(ref['task'][n]), str(ref['episode'][n]), int(ref['frame'][n]), int(ref['base_seed'][n])
            if t not in served:
                continue
            obs, _ = L.official_observation(track, t, e, i, served[t])
            trial = f'wire-{n}'
            await ws.send(pack(dict(base, trial_id=trial, request_id=f'{trial}-reset', type='reset', seed=s)))
            assert (await recv(ws, 30))['type'] == 'reset_ack'
            await ws.send(pack(dict(base, trial_id=trial, request_id=f'{trial}-infer', type='infer', observation=obs)))
            r = await recv(ws)
            assert r['type'] == 'infer_result' and r['sample_seed'] == sample_seed(s, 0), r
            rows.append(dict(task=t, episode=e, frame=i, base_seed=s,
                             max_abs_vs_trainer=float(np.abs(r['actions'].astype(np.float64) - ref['reference'][n]).max()),
                             exact=bool(np.array_equal(r['actions'], ref['reference'][n])), infer_ms=round(r['server_timing']['infer_ms'], 1)))
    return rows


async def main(a):
    url = f'ws://127.0.0.1:{a.port}'
    track = L.load_track(a.track)
    manifest = json.loads(pathlib.Path(a.manifest).read_text())
    lo, hi = np.asarray(track['action_lower'], dtype='<f4'), np.asarray(track['action_upper'], dtype='<f4')
    async with opened(url) as ws:
        md = await recv(ws, 30)
    async with opened(url) as ws:
        md2 = await recv(ws, 30)
    greeting = dict(
        ready=md.get('protocol') == 'tower-infer-v1' and md.get('type') == 'metadata' and md.get('ready') is True,
        identity_matches_manifest=md.get('policy_id') == manifest['policy_id'] and md.get('artifact_identity') == manifest['artifact_identity'],
        plugin=[md.get('plugin'), md.get('plugin_version')], plugin_ok=[md.get('plugin'), md.get('plugin_version')] == ['task123-pi05-mt-camfix', '1'],
        specs_equal_track=md.get('observation_spec') == observation_spec(track) and md.get('action_spec') == action_spec(track),
        seed=[md.get('seed_scheme'), md.get('seed_mode'), md.get('supports_seed_reset')], stable=md == md2,
        track_sha256_reported=(md.get('config_metadata') or {}).get('track_sha256') == manifest['track_sha256'])
    variants = [await check_variant(url, track, v, lo, hi) for v in track['variants']]
    synth = L.synthetic_observation(track, track['variants'][0])
    reset_required = await rejected(url, track, synth, md, 'no-reset', reset_first=False)
    served = [v['id'] for v in track['variants']]
    invalid_ids = ['task4-2_full_tower_pushdown_2', 'task9-9_made_up_9'] + [t for t in MODEL_TASKS if t not in served]
    invalid = {x: await rejected(url, track, dict(synth, task_variant=x), md, f'bad-{n}') for n, x in enumerate(invalid_ids)}
    conc = await concurrent(url, track, md)
    wire_rows = await wire(url, track, md, a.reference) if a.reference else []
    passed = dict(
        greeting=all(greeting[k] for k in ('ready', 'identity_matches_manifest', 'plugin_ok', 'specs_equal_track', 'stable',
                                            'track_sha256_reported')) and greeting['seed'] == ['tower-seed-stream-v1', 'sample_seed', True],
        variants=len(variants) == len(served) and all(v['repeated_reset_equal'] for v in variants),
        reset_required=reset_required == ('reset_required', 'error', 1008),
        invalid_task_variant=all(r == ('invalid_task_variant', 'error', 1008) for r in invalid.values()),
        concurrent_9=conc['all_ok'],
        wire=(not a.reference) or (bool(wire_rows) and max(r['max_abs_vs_trainer'] for r in wire_rows) <= a.tol))
    result = dict(scope='localhost protocol self-check of serve_mt.py; synthetic and static demonstration inputs; not a '
                        'public endpoint and not a closed-loop result',
                  port=a.port, track=str(a.track), track_id=track['id'], policy_id=md['policy_id'],
                  artifact_identity=md['artifact_identity'], greeting=greeting, variants=variants,
                  reset_required=reset_required, invalid_task_variant=invalid, concurrent=conc, wire_tol=a.tol,
                  wire_max_abs=max((r['max_abs_vs_trainer'] for r in wire_rows), default=None),
                  wire_exact=sum(r['exact'] for r in wire_rows), wire_rows=wire_rows, passed=passed, all_passed=all(passed.values()))
    pathlib.Path(a.output).write_text(json.dumps(result, indent=2))
    print('MT_PROTOCOL_CHECK', json.dumps(dict(passed=passed, wire_max_abs=result['wire_max_abs'], wire_n=len(wire_rows))), flush=True)
    sys.exit(0 if result['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--track', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--reference', help='wire_reference_<tag>.npz from test_mt_parity.py')
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--output', required=True)
    asyncio.run(main(ap.parse_args()))
