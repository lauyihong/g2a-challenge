"""CPU test of autodl/greeting_probe_molmo.py against the exact greeting serve_molmo.py would send (2026-10-20).

Builds the greeting with the real serve_molmo.MolmoCandidate.metadata() (manifest stub, no model, no GPU), with
A.PLUGIN / A.VERSION set exactly as serve_molmo.main() does, serves it on 127.0.0.1:PORT for a few seconds, and runs
the probe (subprocess, same interpreter, -I -B) on: the matching settings, a wrong policy id, a wrong dtype, a wrong
done-hold, and a port nothing listens on. Expected exit codes 0 / 4 / 4 / 4 / 5.
usage: $W/venv/bin/python -I -B test_greeting_probe.py --port 9393 --dead-port 9394
"""
import sys
sys.dont_write_bytecode = True
import json
import time
import socket
import asyncio
import pathlib
import argparse
import threading
import subprocess
import importlib.util

import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
W = B / 'molmoact2_20261020'
HERE = pathlib.Path(__file__).resolve().parent
PROBE = HERE.parent / 'autodl' / 'greeting_probe_molmo.py'
ID = 'eval-molmo-E1-006000-fp32amp-hold100-camfix-mean8'


def listening(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(('127.0.0.1', port)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--dead-port', type=int, required=True)
    a = ap.parse_args()
    assert not listening(a.port) and not listening(a.dead_port), 'test ports must be free'
    spec = importlib.util.spec_from_file_location('serve_molmo', W / 'serve/serve_molmo.py')
    S = importlib.util.module_from_spec(spec)
    sys.modules['serve_molmo'] = S
    spec.loader.exec_module(S)
    track = json.loads((S.H / 'task3-2_track_10hz.json').read_text())
    manifest = dict(policy_id=ID, artifact_identity='sha256:' + '0' * 64, track_sha256='test',
                    camera_order=['left_back_camera', 'left_wrist_camera', 'back_wrist_camera'])
    S.A.PLUGIN, S.A.VERSION = S.PLUGIN, S.plugin_version('mean8', 'fp32-amp', 100, False)   # as serve_molmo.main()
    cand = S.MolmoCandidate(track, manifest, None, 'mean8', np.zeros(8, np.float32), done_hold=100, serve_dtype='fp32-amp')
    greeting = S.A.pack(cand.metadata())
    from websockets.asyncio.server import serve
    stop = threading.Event()

    async def handler(ws):
        await ws.send(greeting)
        try:
            async for _ in ws:
                pass
        except Exception:
            pass

    async def run_server():
        async with serve(handler, '127.0.0.1', a.port, compression=None, max_size=S.A.MAX_BYTES):
            while not stop.is_set():
                await asyncio.sleep(0.1)
    th = threading.Thread(target=lambda: asyncio.run(run_server()), daemon=True)
    th.start()
    for _ in range(50):
        if listening(a.port):
            break
        time.sleep(0.1)
    proto = str(B / 'closed_loop_20261012/official')
    cases = [('match', a.port, ID, 'fp32-amp', 100, 0), ('wrong_policy_id', a.port, ID + 'x', 'fp32-amp', 100, 4),
             ('wrong_dtype', a.port, ID, 'bf16', 100, 4), ('wrong_hold', a.port, ID, 'fp32-amp', 0, 4),
             ('unreachable', a.dead_port, ID, 'fp32-amp', 100, 5)]
    results, ok = [], True
    for name, port, pid, dt, hold, want in cases:
        p = subprocess.run([sys.executable, '-I', '-B', str(PROBE), '--port', str(port), '--policy-id', pid, '--mode', 'mean8',
                            '--dtype', dt, '--hold', str(hold), '--protocol-dir', proto], capture_output=True, text=True, timeout=120)
        line = (p.stdout.strip().splitlines() or [''])[-1][:300]
        results.append(dict(case=name, rc=p.returncode, want=want, ok=p.returncode == want, line=line))
        ok &= p.returncode == want
        print(name, p.returncode, 'want', want, line, flush=True)
    stop.set()
    th.join(timeout=10)
    print('GREETING_PROBE_TEST', 'PASS' if ok else 'FAIL', json.dumps(dict(plugin_version=S.A.VERSION)), flush=True)
    (HERE / 'test_greeting_probe.json').write_text(json.dumps(dict(ok=ok, results=results), indent=1))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
