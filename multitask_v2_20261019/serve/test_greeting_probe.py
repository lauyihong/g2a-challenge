"""CPU test of v007/autodl/greeting_probe_mt2.py against the REAL serve_mt2 greeting (no model, no GPU).

A greeting-only localhost server is built from serve_mt2 in CPU test mode: MT2Predictor(load_params=False) +
MT2Candidate.build(track, manifest, predictor, mode) behind the frozen adapter's handler_factory, with the process-wide
plugin name/version exactly as serve_mt2.main sets them; it answers the metadata greeting (requests are never sent).
The probe is then run as a subprocess with the Aliyun copies of tower_protocol.py and the official Task3-2 track:
  ok          official track, allowed id                         -> exit 0 and a POLICY_ID= line
  pin_id      --policy-id of the other stage                     -> exit 4
  pin_ident   --identity that differs                            -> exit 4
  mode        --mode sample10 against a mean8 server             -> exit 4
  not_allowed allowed ids without the served id                  -> exit 4
  track       server on the six-variant LOCAL test track         -> exit 4 (track sha differs from the official track)
  unreachable a closed port                                      -> exit 5
usage: MT2_CPU_TEST=1 python test_greeting_probe.py --out tests/greeting_probe.json
"""
import os
import sys
import json
import asyncio
import hashlib
import argparse
import pathlib
import subprocess

os.environ['MT2_CPU_TEST'] = '1'
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import serve_mt2 as S  # noqa: E402

PROBE = HERE / 'v007/autodl/greeting_probe_mt2.py'
PROTO_DIR = S.H / 'official'
TRACK32 = S.H / 'task3-2_track_10hz.json'
TRACK6 = HERE / 'test_track_task123_local.json'
IDS = 'eval-pi05-MT2-s2final-camfix-mean8,eval-pi05-MT2-s1final-camfix-mean8'


def candidate(track_path, policy_id, mode):
    pred = S.MT2Predictor(S.RUN_STAGE1, 'final', load_params=False)
    track = json.loads(track_path.read_text())
    ident = 'sha256:' + hashlib.sha256(f'{policy_id}-{track_path.name}'.encode()).hexdigest()
    manifest = dict(policy_id=policy_id, artifact_identity=ident, track_sha256=S.sha(track_path))
    S.A.PLUGIN, S.A.VERSION = S.PLUGIN, S.plugin_version(mode)
    return S.MT2Candidate.build(track, manifest, pred, mode), ident


async def probe(port, *extra):
    cmd = [sys.executable, '-I', '-B', str(PROBE), '--port', str(port), '--protocol-dir', str(PROTO_DIR), '--track', str(TRACK32), *extra]
    p = await asyncio.create_subprocess_exec(*cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out, _ = await asyncio.wait_for(p.communicate(), 120)
    return p.returncode, out.decode().strip().splitlines()


async def main(a):
    from websockets.asyncio.server import serve
    results = {}
    shared, ident = candidate(TRACK32, 'eval-pi05-MT2-s1final-camfix-mean8', 'mean8')
    async with serve(lambda ws: S.A.handler_factory(shared.connection())(ws), '127.0.0.1', a.port, compression=None,
                     max_size=S.A.MAX_BYTES, ping_timeout=None):
        results['ok'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS)
        results['ok_pinned'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS, '--policy-id',
                                           'eval-pi05-MT2-s1final-camfix-mean8', '--identity', ident[:23])
        results['pin_id'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS, '--policy-id', 'eval-pi05-MT2-s2final-camfix-mean8')
        results['pin_ident'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS, '--identity', 'sha256:0000000000000000')
        results['mode'] = await probe(a.port, '--mode', 'sample10', '--allowed-ids', IDS)
        results['not_allowed'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', 'eval-pi05-MT2-s2final-camfix-mean8')
    shared6, _ = candidate(TRACK6, 'eval-pi05-MT2-s1final-camfix-mean8', 'mean8')
    async with serve(lambda ws: S.A.handler_factory(shared6.connection())(ws), '127.0.0.1', a.port, compression=None,
                     max_size=S.A.MAX_BYTES, ping_timeout=None):
        results['track'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS)
    results['unreachable'] = await probe(a.port, '--mode', 'mean8', '--allowed-ids', IDS)
    want = dict(ok=0, ok_pinned=0, pin_id=4, pin_ident=4, mode=4, not_allowed=4, track=4, unreachable=5)
    passed = {k: results[k][0] == v for k, v in want.items()}
    passed['ok_prints_policy_id'] = any(x.startswith('POLICY_ID=eval-pi05-MT2-s1final-camfix-mean8 IDENTITY=' + ident[:23])
                                        for x in results['ok'][1])
    out = dict(scope='CPU test of greeting_probe_mt2.py against the real serve_mt2 metadata greeting (no model)',
               probe_sha256=S.sha(PROBE), results={k: dict(rc=v[0], lines=v[1]) for k, v in results.items()},
               passed=passed, all_passed=all(passed.values()))
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print('MT2_GREETING_PROBE_TEST', json.dumps(dict(passed=passed)), flush=True)
    sys.exit(0 if out['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=9297)
    asyncio.run(main(ap.parse_args()))
