"""Public self-check of the pi05-mt route (Cloudflare Quick Tunnel -> path-protected gateway -> serve_mt.py on 9260).
Runs the checks of test_mt_protocol.py over the public wss URL instead of ws://127.0.0.1:9260; not a closed-loop result.
  * greeting equals the metadata stored by enable_public_route_mt.py and the frozen manifest; specs equal the track's;
  * every variant of the official Task1-3 track: two resets -> identical chunks, bounds, seeds, dt_s;
  * reset_required, invalid task_variant (task4-2, a made-up id) -> error + close 1008 through the gateway;
  * 9 concurrent sessions (8 workers + the check's own session; the route allows 12);
  * wire parity: validation-split demonstration frames -> must equal the trainer's chunks (wire_reference_w16.npz);
  * the same URL with '-invalid' appended -> HTTP 404.
The URL is read from private/public_probe_config_mt_pi05-mt.json and is never printed or written; errors are reported by
exception type only. usage: <openpi venv python> public_probe_mt.py --output tests/public_probe_mt_<date>.json
"""
import sys
import json
import time
import asyncio
import pathlib
import argparse
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_mt_protocol as T  # noqa: E402  (adds the official tower_protocol to sys.path)
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import InvalidStatus  # noqa: E402

PRIV = pathlib.Path('/nvme4/tower-challenge-training/deployment/task32_20261012/private')
KEY = 'pi05-mt'


def plain(o):
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if hasattr(o, 'tolist'):
        return o.tolist()
    return o


async def step(name, coro, out):
    tic = time.monotonic()
    try:
        out[name] = dict(ok=True, value=await coro, wall_s=round(time.monotonic() - tic, 2))
    except Exception as exc:  # type only: messages may contain the URL
        out[name] = dict(ok=False, error_type=type(exc).__name__, wall_s=round(time.monotonic() - tic, 2))


async def main(a):
    entry = json.loads((PRIV / f'public_probe_config_mt_{KEY}.json').read_text())[KEY]
    url, stored = entry['url'], entry['metadata']
    assert url.startswith('wss://') and f'/policy/{KEY}/' in url
    track = T.L.load_track(a.track)
    manifest = json.loads(pathlib.Path(a.manifest).read_text())
    lo, hi = np.asarray(track['action_lower'], dtype='<f4'), np.asarray(track['action_upper'], dtype='<f4')
    r = {}

    async def greet():
        tic = time.monotonic()
        async with T.opened(url) as ws:
            md = await T.recv(ws, 20)
        ms = (time.monotonic() - tic) * 1000
        return dict(open_plus_metadata_ms=round(ms, 1), equals_stored_metadata=plain(md) == stored,
                    identity_matches_manifest=md.get('policy_id') == manifest['policy_id'] and md.get('artifact_identity') == manifest['artifact_identity'],
                    specs_equal_track=md.get('observation_spec') == T.observation_spec(track) and md.get('action_spec') == T.action_spec(track),
                    policy_id=md.get('policy_id'), artifact_identity=md.get('artifact_identity'), md=md)
    await step('greeting', greet(), r)
    md = r['greeting']['value'].pop('md') if r['greeting']['ok'] else {'policy_id': manifest['policy_id']}
    for v in track['variants']:
        await step('variant:' + v['id'], T.check_variant(url, track, v, lo, hi), r)
    synth = T.L.synthetic_observation(track, track['variants'][0])
    await step('reset_required', T.rejected(url, track, synth, md, 'pub-no-reset', reset_first=False), r)
    for n, bad in enumerate(['task4-2_full_tower_pushdown_2', 'task9-9_made_up_9']):
        await step('invalid:' + bad, T.rejected(url, track, dict(synth, task_variant=bad), md, f'pub-bad-{n}'), r)
    await step('concurrent_9', T.concurrent(url, track, md), r)
    await step('wire', T.wire(url, track, md, a.reference), r)

    async def bad_path():
        try:
            async with connect(url + '-invalid', open_timeout=15):
                return 'accepted'
        except InvalidStatus as exc:
            return exc.response.status_code
    await step('invalid_path', bad_path(), r)

    g = r['greeting']
    wire_rows = r['wire']['value'] if r['wire']['ok'] else []
    passed = dict(
        greeting=g['ok'] and all(g['value'][k] for k in ('equals_stored_metadata', 'identity_matches_manifest', 'specs_equal_track')),
        variants=all(r['variant:' + v['id']]['ok'] and r['variant:' + v['id']]['value']['repeated_reset_equal'] for v in track['variants']),
        reset_required=r['reset_required']['ok'] and tuple(r['reset_required']['value']) == ('reset_required', 'error', 1008),
        invalid_task_variant=all(r['invalid:' + b]['ok'] and tuple(r['invalid:' + b]['value']) == ('invalid_task_variant', 'error', 1008)
                                 for b in ['task4-2_full_tower_pushdown_2', 'task9-9_made_up_9']),
        concurrent_9=r['concurrent_9']['ok'] and r['concurrent_9']['value']['all_ok'],
        wire=bool(wire_rows) and max(x['max_abs_vs_trainer'] for x in wire_rows) <= a.tol,
        invalid_path_404=r['invalid_path']['ok'] and r['invalid_path']['value'] == 404)
    result = dict(scope='public wss self-check through Quick Tunnel + gateway route pi05-mt; synthetic and validation-split '
                        'demonstration inputs; not a closed-loop result; URL not recorded',
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), route=KEY, track=str(a.track), track_id=track['id'],
                  manifest=str(a.manifest), reference=str(a.reference), checks=r, passed=passed, all_passed=all(passed.values()),
                  wire_n=len(wire_rows), wire_exact=sum(x['exact'] for x in wire_rows),
                  wire_max_abs=max((x['max_abs_vs_trainer'] for x in wire_rows), default=None))
    text = json.dumps(result, indent=2, default=str)
    assert url not in text and url.split('/policy/')[0] not in text
    pathlib.Path(a.output).write_text(text)
    print('MT_PUBLIC_PROBE', json.dumps(dict(passed=passed, wire_n=result['wire_n'], wire_max_abs=result['wire_max_abs'])), flush=True)
    sys.exit(0 if result['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--track', default=str(HERE / 'official_track_task123_10hz.json'))
    ap.add_argument('--manifest', default=str(HERE / 'pi05-mtc_manifest.json'))
    ap.add_argument('--reference', default=str(HERE / 'tests/wire_reference_w16.npz'))
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--output', required=True)
    asyncio.run(main(ap.parse_args()))
