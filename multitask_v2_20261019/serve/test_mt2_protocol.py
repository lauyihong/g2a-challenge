"""Test 2b + 3 of serve_mt2.py: tower-infer-v1 self-check of a locally served serve_mt2.py, per task variant, plus wire
parity and latency. Copy-and-extend of deployment/task_mt_20261017/test_mt_protocol.py (not edited). Localhost only;
CPU only on this side; not a closed-loop result.

  * greeting: metadata ready, policy_id / artifact_identity / plugin / plugin_version (1-<mode>) equal the frozen
    manifest, inference_mode / phase_input in policy_metadata, observation_spec and action_spec equal the track's
    (tower_protocol), seed scheme, stable across connections, track sha reported;
  * every variant of the served track, synthetic inputs (all-zero images, in-bound joints): two resets with seed 42 on
    ONE connection -> reset_ack; infer at step 0 and 16 -> [16,16] <f4, finite, within the track bounds, sample_index /
    sample_seed of tower-seed-stream-v1, dt_s 0.1, identity echoed; the second trial's first chunk equals the first
    trial's (the reset clears the counters: a stale history would change the step-0 counters of trial 2);
  * reset_required: infer before any reset is refused; invalid task_variant: task4-2, a made-up id and every model
    variant the served track does not list -> error invalid_task_variant and close 1008;
  * 9 concurrent sessions each reset + infer;
  * wire parity (needs --reference from test_mt2_parity.py): every scripted trial (per task 'regular' steps 0/16/32 and
    'partial' 0/16/21/37 on validation frames, delivered orientation) replayed (a) sequentially on ONE connection with a
    reset per trial and (b) as 3 concurrent connections with interleaved requests; every returned chunk must equal the
    in-process reference exactly (max abs <= --tol, 0.0 expected) - this exercises the per-connection counters
    (sync / returned / reset) over the wire;
  * latency (test 3): server infer_ms and client round trip of every wire request, plus a sequential run of --latency-n
    requests on Task3-2 validation frames at 16-step spacing (median / p95 / max).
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
sys.dont_write_bytecode = True
from tower_protocol import pack, unpack, sample_seed, MAX_BYTES, observation_spec, action_spec  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
import mt2_testlib as L  # noqa: E402

PLUGIN = 'task123-pi05-mt2-events-camfix'
MODEL_TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
               'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']


def opened(url):
    return connect(url, compression=None, max_size=MAX_BYTES, ping_timeout=None)


async def recv(ws, timeout=600):
    return unpack(await asyncio.wait_for(ws.recv(), timeout))


def stats(xs):
    xs = np.asarray(xs, dtype=float)
    return dict(n=int(len(xs)), median=round(float(np.median(xs)), 1), p95=round(float(np.percentile(xs, 95)), 1),
                max=round(float(xs.max()), 1)) if len(xs) else None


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
                first_chunk_back_arm_mean=np.round(first[0][:, 8:16].mean(0), 4).tolist())


async def rejected(url, obs, md, tag, reset_first=True):
    """Returns (error code, message type, close code) for one request on a fresh connection."""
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


def load_reference(path, track):
    ref = np.load(path)
    instr = {v['id']: v['instruction'] for v in track['variants']}
    trials = []
    for n in range(len(ref['trial_task'])):
        t, e = str(ref['trial_task'][n]), str(ref['trial_episode'][n])
        reqs = [j for j in range(len(ref['req_trial'])) if int(ref['req_trial'][j]) == n]
        reqs.sort(key=lambda j: int(ref['req_k'][j]))
        trials.append(dict(index=n, task=t, episode=e, kind=str(ref['trial_kind'][n]), base_seed=int(ref['trial_base_seed'][n]),
                           served=t in instr,
                           requests=[dict(k=int(ref['req_k'][j]), step=int(ref['req_step'][j]), frame=int(ref['req_frame'][j]),
                                          actions=ref['actions'][j], features=ref['features'][j]) for j in reqs]))
    return str(ref['mode']), trials


async def run_trial(ws, md, track, trial, session, obs_cache, tag, rows, pause=None):
    instr = {v['id']: v['instruction'] for v in track['variants']}
    base = dict(protocol='tower-infer-v1', session_id=session, policy_id=md['policy_id'])
    tid = f'{tag}-{trial["index"]}'
    await ws.send(pack(dict(base, trial_id=tid, request_id=f'{tid}-reset', type='reset', seed=trial['base_seed'])))
    assert (await recv(ws, 60))['type'] == 'reset_ack'
    for q in trial['requests']:
        key = (trial['task'], trial['episode'], q['frame'], q['step'])
        if key not in obs_cache:
            obs_cache[key] = L.official_observation(track, trial['task'], trial['episode'], q['frame'], instr[trial['task']],
                                                    step_index=q['step'])[0]
        tic = time.monotonic()
        await ws.send(pack(dict(base, trial_id=tid, request_id=f'{tid}-{q["k"]}', type='infer', observation=obs_cache[key])))
        r = await recv(ws)
        rtt = (time.monotonic() - tic) * 1000
        assert r['type'] == 'infer_result' and r['sample_index'] == q['k'] and r['sample_seed'] == sample_seed(trial['base_seed'], q['k']), r
        rows.append(dict(tag=tag, trial=trial['index'], task=trial['task'], kind=trial['kind'], k=q['k'], step=q['step'],
                         max_abs_vs_reference=float(np.abs(r['actions'].astype(np.float64) - q['actions']).max()),
                         exact=bool(np.array_equal(r['actions'], q['actions'])), infer_ms=round(r['server_timing']['infer_ms'], 1),
                         rtt_ms=round(rtt, 1)))
        if pause is not None:
            await pause()


async def wire_sequential(url, md, track, trials, obs_cache):
    rows = []
    async with opened(url) as ws:
        await recv(ws, 30)
        for trial in trials:
            await run_trial(ws, md, track, trial, 'wire-seq', obs_cache, 'seq', rows)
    return rows


async def wire_concurrent(url, md, track, trials, obs_cache, n_conn=3):
    rows = []
    groups = [trials[i::n_conn] for i in range(n_conn)]

    async def one(g, c):
        async with opened(url) as ws:
            await recv(ws, 30)
            for trial in g:
                await run_trial(ws, md, track, trial, f'wire-conc-{c}', obs_cache, f'conc{c}', rows, pause=lambda: asyncio.sleep(0))
    await asyncio.gather(*(one(g, c) for c, g in enumerate(groups)))
    return rows


async def latency(url, md, track, n):
    t = 'task3-2_vertical_stacking_2'
    if t not in {v['id'] for v in track['variants']}:
        t = track['variants'][0]['id']
    instr = {v['id']: v['instruction'] for v in track['variants']}[t]
    e = L.episodes(t, ('validation',))[0]
    n_frames = len(L.prepared(t, e, 'state'))
    obs = [L.official_observation(track, t, e, min(16 * k, n_frames - 1), instr, step_index=16 * k)[0] for k in range(n)]
    infer, rtt = [], []
    async with opened(url) as ws:
        await recv(ws, 30)
        base = dict(protocol='tower-infer-v1', session_id='latency', policy_id=md['policy_id'], trial_id='latency-0')
        await ws.send(pack(dict(base, request_id='lat-reset', type='reset', seed=7)))
        assert (await recv(ws, 60))['type'] == 'reset_ack'
        for k in range(n):
            tic = time.monotonic()
            await ws.send(pack(dict(base, request_id=f'lat-{k}', type='infer', observation=obs[k])))
            r = await recv(ws)
            rtt.append((time.monotonic() - tic) * 1000)
            assert r['type'] == 'infer_result'
            infer.append(r['server_timing']['infer_ms'])
    return dict(task=t, episode_split='validation', requests=n, server_infer_ms=stats(infer), client_rtt_ms=stats(rtt),
                first_request_server_ms=round(infer[0], 1))


async def main(a):
    url = f'ws://127.0.0.1:{a.port}'
    track = L.load_track(a.track)
    manifest = json.loads(pathlib.Path(a.manifest).read_text())
    lo, hi = np.asarray(track['action_lower'], dtype='<f4'), np.asarray(track['action_upper'], dtype='<f4')
    async with opened(url) as ws:
        md = await recv(ws, 30)
    async with opened(url) as ws:
        md2 = await recv(ws, 30)
    pm = md.get('policy_metadata') or {}
    greeting = dict(
        ready=md.get('protocol') == 'tower-infer-v1' and md.get('type') == 'metadata' and md.get('ready') is True,
        identity_matches_manifest=md.get('policy_id') == manifest['policy_id'] and md.get('artifact_identity') == manifest['artifact_identity'],
        plugin=[md.get('plugin'), md.get('plugin_version')],
        plugin_ok=[md.get('plugin'), md.get('plugin_version')] == [PLUGIN, f'1-{a.mode}'] == [manifest['plugin'], manifest['plugin_version']],
        policy_metadata=pm, mode_ok=pm.get('inference_mode') == a.mode == manifest['inference_mode'] and pm.get('phase_input') == 'events',
        specs_equal_track=md.get('observation_spec') == observation_spec(track) and md.get('action_spec') == action_spec(track),
        seed=[md.get('seed_scheme'), md.get('seed_mode'), md.get('supports_seed_reset')], stable=md == md2,
        track_sha256_reported=(md.get('config_metadata') or {}).get('track_sha256') == manifest['track_sha256'])
    variants = [await check_variant(url, track, v, lo, hi) for v in track['variants']]
    synth = L.synthetic_observation(track, track['variants'][0])
    reset_required = await rejected(url, synth, md, 'no-reset', reset_first=False)
    served = [v['id'] for v in track['variants']]
    invalid_ids = ['task4-2_full_tower_pushdown_2', 'task9-9_made_up_9'] + [t for t in MODEL_TASKS if t not in served]
    invalid = {x: await rejected(url, dict(synth, task_variant=x), md, f'bad-{n}') for n, x in enumerate(invalid_ids)}
    conc = await concurrent(url, track, md)
    wire_seq, wire_conc, ref_mode, trials = [], [], None, []
    if a.reference:
        ref_mode, trials = load_reference(a.reference, track)
        trials = [t for t in trials if t['served']]
        obs_cache = {}
        wire_seq = await wire_sequential(url, md, track, trials, obs_cache)
        wire_conc = await wire_concurrent(url, md, track, trials, obs_cache)
    lat = await latency(url, md, track, a.latency_n)
    wire_rows = wire_seq + wire_conc
    passed = dict(
        greeting=all(greeting[k] for k in ('ready', 'identity_matches_manifest', 'plugin_ok', 'mode_ok', 'specs_equal_track',
                                            'stable', 'track_sha256_reported'))
        and greeting['seed'] == ['tower-seed-stream-v1', 'sample_seed', True],
        variants=len(variants) == len(served) and all(v['repeated_reset_equal'] for v in variants),
        reset_required=reset_required == ('reset_required', 'error', 1008),
        invalid_task_variant=all(r == ('invalid_task_variant', 'error', 1008) for r in invalid.values()),
        concurrent_9=conc['all_ok'],
        wire=(not a.reference) or (ref_mode == a.mode and bool(wire_rows) and len(wire_seq) == len(wire_conc)
                                   and max(r['max_abs_vs_reference'] for r in wire_rows) <= a.tol))
    result = dict(scope='localhost protocol self-check of serve_mt2.py; synthetic and static demonstration inputs '
                        '(validation episodes only); not a public endpoint and not a closed-loop result',
                  port=a.port, track=str(a.track), track_id=track['id'], policy_id=md['policy_id'], mode=a.mode,
                  artifact_identity=md['artifact_identity'], greeting=greeting, variants=variants,
                  reset_required=reset_required, invalid_task_variant=invalid, concurrent=conc, wire_tol=a.tol,
                  wire_reference_mode=ref_mode, wire_trials=len(trials), wire_requests=len(wire_rows),
                  wire_max_abs=max((r['max_abs_vs_reference'] for r in wire_rows), default=None),
                  wire_exact=sum(r['exact'] for r in wire_rows),
                  wire_latency=dict(server_infer_ms=stats([r['infer_ms'] for r in wire_rows]),
                                    client_rtt_ms=stats([r['rtt_ms'] for r in wire_rows])),
                  latency=lat, wire_rows=wire_rows, passed=passed, all_passed=all(passed.values()))
    pathlib.Path(a.output).write_text(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print('MT2_PROTOCOL_CHECK', json.dumps(dict(passed=passed, wire_max_abs=result['wire_max_abs'], wire_n=len(wire_rows),
                                                latency=lat)), flush=True)
    sys.exit(0 if result['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--track', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--mode', choices=['mean8', 'sample10'], default='mean8')
    ap.add_argument('--reference', help='wire_reference_<tag>.npz from test_mt2_parity.py')
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--latency-n', type=int, default=30)
    ap.add_argument('--output', required=True)
    asyncio.run(main(ap.parse_args()))
