"""All-ten-task RAX-AM endpoint v6 (2026-11-01): one WebSocket policy server for the official "all ten tasks" 30 Hz entry that
routes each connection, by the worker's X-Tower-Task-Variant header (the routing key the official docs name), to the
RAX-AM (learned skill selector + skill executor, classical perception) endpoint running for that task family.
Copied from v5/all10am/all10am_dispatch.py; only the docstring, names, the routing table (now builds_v6.json, one entry per build) and a refusal to overwrite a frozen manifest differ. The relay is unchanged.
  build v6a, policy all10-rax-am-v6a: task5-3 -> 127.0.0.1:9790  task5-3-rax-am-v4b (bundle rax-am-t5-v2s.9b-h: v2s.5-h + slowed window + slot corner measurement)
  build v6b, policy all10-rax-am-v6b: task5-3 -> 127.0.0.1:9791  task5-3-rax-am-v4c (bundle rax-am-t5-v2s.9c-h: 9b + fixed hand height compensation of the slowed window)
  both, as v5: task1-*, task2-*, task3-* -> 9711 task123-rax-am-v4; task4-2 / task4-3 -> 9750 / 9751 task4-{2,3}-rax-am-v2; task5-2 -> 9756 task5-2-rax-am-v3
The backends are not modified. Every message is relayed unchanged except:
  server -> worker: policy_id, plugin and plugin_version are set to this endpoint's values; in the metadata message also
                    artifact_identity (sha256 of the canonical JSON of the backend identity table, frozen at --freeze);
  worker -> server: policy_id is set back to the backend's own policy_id (the backends check it).
Images and arrays stay MessagePack extension bytes (no decoding). A connection without the header is routed to the
Task1-3 backend (metadata-only probes).
usage: all10am_dispatch.py --build B --freeze      probe all backends, check specs, write the manifest of build B (a build's manifest is never overwritten with another identity)
       all10am_dispatch.py --build B --port P      serve (refuses to start if any backend identity differs from the manifest)
"""
import argparse
import asyncio
import hashlib
import json
import pathlib
import sys

import msgpack
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HERE = pathlib.Path(__file__).resolve().parent
TRACK = HERE / 'official_track_all10_30hz.json'
BUILDS = HERE / 'builds_v6.json'
MANIFEST, POLICY_ID, BACKENDS = None, None, None   # set from --build
PLUGIN, PLUGIN_VERSION = 'rax-am-all10-dispatch', '6'
LIMIT = 64 * 2**20
DEFAULT_VARIANT = 'task1-2_tower_transfer_2'
HEADERS = ('X-Tower-Task-Variant', 'X-Tower-Track-Version', 'X-Tower-Evaluation-Version')


def load_build(build, builds_file):
    global MANIFEST, POLICY_ID, BACKENDS
    cfg = json.loads(pathlib.Path(builds_file).read_text())
    b = cfg['builds'][build]
    POLICY_ID = b['policy_id']
    BACKENDS = dict(cfg['common'], **b['overrides'])
    MANIFEST = HERE / 'serve' / f'rax-am-all10-{build}_manifest.json'


def unpack(raw):
    return msgpack.unpackb(raw, raw=False, strict_map_key=False, ext_hook=lambda code, data: msgpack.ExtType(code, data))


def pack(value):
    return msgpack.packb(value, use_bin_type=True)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


async def backend_metadata(variant):
    async with connect(f'ws://127.0.0.1:{BACKENDS[variant]}', additional_headers={'X-Tower-Task-Variant': variant},
                       compression=None, max_size=LIMIT, open_timeout=10) as ws:
        return unpack(await asyncio.wait_for(ws.recv(), 10))


def spec_view(md):
    return {k: md.get(k) for k in ('protocol', 'observation_spec', 'action_spec', 'supports_seed_reset')}


async def freeze():
    track = json.loads(TRACK.read_text())
    assert {v['id'] for v in track['variants']} == set(BACKENDS), 'track variants differ from the routing table'
    sys.path.insert(0, '/nvme4/tower-challenge-training/closed_loop_20261012/official')
    from tower_protocol import action_spec, observation_spec
    want = dict(observation_spec=observation_spec(track), action_spec=action_spec(track))
    table = {}
    for variant, port in BACKENDS.items():
        md = await backend_metadata(variant)
        assert md.get('type') == 'metadata' and md.get('ready'), f'{variant}: backend not ready'
        for k, v in want.items():
            assert json.loads(canonical(md.get(k))) == json.loads(canonical(v)), f'{variant}: {k} differs from the all-ten track'
        table[variant] = dict(port=port, policy_id=md['policy_id'], artifact_identity=md['artifact_identity'],
                              plugin=md.get('plugin'), plugin_version=md.get('plugin_version'), seed_mode=md.get('seed_mode'))
        print(f'{variant:34s} {port} {md["policy_id"]} {md["artifact_identity"][:23]}...', flush=True)
    identity = 'sha256:' + hashlib.sha256(canonical(table).encode()).hexdigest()
    manifest = dict(policy_id=POLICY_ID, artifact_identity=identity, plugin=PLUGIN, plugin_version=PLUGIN_VERSION,
                    identity_algorithm='sha256(canonical JSON of the per-variant backend table; sort_keys; compact separators)',
                    track_sha256=hashlib.sha256(TRACK.read_bytes()).hexdigest(), backends=table)
    MANIFEST.parent.mkdir(exist_ok=True)
    if MANIFEST.exists() and json.loads(MANIFEST.read_text())['artifact_identity'] != identity:
        raise SystemExit(f'{MANIFEST.name} exists with another identity; a changed backend needs a new build name (REFREEZE_T4.md)')
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print('FROZEN', POLICY_ID, identity, flush=True)


async def main(port):
    manifest = json.loads(MANIFEST.read_text())
    for variant, entry in manifest['backends'].items():
        md = await backend_metadata(variant)
        if (md.get('policy_id'), md.get('artifact_identity')) != (entry['policy_id'], entry['artifact_identity']):
            raise SystemExit(f'{variant}: backend identity changed since freeze; refusing to start')
    ident = manifest['artifact_identity']

    async def handle(ws):
        variant = ws.request.headers.get('X-Tower-Task-Variant') or DEFAULT_VARIANT
        entry = manifest['backends'].get(variant)
        if entry is None:
            await ws.close(code=1008)
            return
        headers = {k: ws.request.headers[k] for k in HEADERS if k in ws.request.headers}
        headers.setdefault('X-Tower-Task-Variant', variant)
        try:
            async with connect(f'ws://127.0.0.1:{entry["port"]}', additional_headers=headers, compression=None,
                               max_size=LIMIT, ping_timeout=None, open_timeout=10) as be:

                async def up():   # worker -> backend
                    async for raw in ws:
                        m = unpack(raw)
                        if isinstance(m, dict) and 'policy_id' in m:
                            m['policy_id'] = entry['policy_id']
                        await be.send(pack(m))

                async def down():   # backend -> worker
                    async for raw in be:
                        m = unpack(raw)
                        if isinstance(m, dict):
                            if 'policy_id' in m:
                                m['policy_id'] = POLICY_ID
                            if 'plugin' in m:
                                m['plugin'] = PLUGIN
                            if 'plugin_version' in m:
                                m['plugin_version'] = PLUGIN_VERSION
                            if m.get('type') == 'metadata':
                                m['artifact_identity'] = ident
                        await ws.send(pack(m))

                tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                for t in done:
                    if t.exception() and not isinstance(t.exception(), ConnectionClosed):
                        print(f'relay error {variant}: {type(t.exception()).__name__}', flush=True)
        except (OSError, ConnectionClosed) as exc:
            print(f'backend error {variant}: {type(exc).__name__}', flush=True)
        finally:
            code = be.close_code if 'be' in dir() and be.close_code in (1000, 1001, 1008, 1009, 1011, 1012, 1013) else 1000
            await ws.close(code=code)

    async with serve(handle, '127.0.0.1', port, compression=None, max_size=LIMIT, ping_timeout=None):
        print(f'READY_LOCALHOST {port} {POLICY_ID} {ident}', flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--port', type=int)
    ap.add_argument('--build', required=True)
    ap.add_argument('--builds-file', default=str(BUILDS))
    a = ap.parse_args()
    assert a.freeze or a.port, '--port'
    load_build(a.build, a.builds_file)
    asyncio.run(freeze() if a.freeze else main(a.port))
