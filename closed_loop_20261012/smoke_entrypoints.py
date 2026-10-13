"""Start the real CLI for each candidate locally, check it, and always stop it."""
import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from websockets.asyncio.client import connect
from check_tower_current import Client, fixtures, wire_unpack
from tower_current_adapter import C, ROOT, HERE, MAX_BYTES, write


async def main(results):
    track = json.loads((HERE / 'task3-2_track_10hz.json').read_text())
    obs, _, _, _ = fixtures(track, per_episode=1)
    report = dict(passed=True, localhost_only=True, models={})
    for kind, python in [('act', ROOT / '.venv/bin/python'), ('pi05', C / 'vendor/openpi/.venv/bin/python')]:
        manifest = results / kind / 'candidate_manifest.json'
        expected = json.loads((results / kind / 'metadata.json').read_text())
        # Choose a free loopback port; no external network or model endpoint.
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        command = [str(python), '-u', str(HERE / 'tower_current_adapter.py'), '--kind', kind,
                   '--manifest', str(manifest), '--port', str(port)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', XLA_FLAGS='--xla_gpu_enable_triton_gemm=false',
                   XLA_PYTHON_CLIENT_MEM_FRACTION='.60', WANDB_MODE='disabled', HF_HUB_OFFLINE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', OPENBLAS_NUM_THREADS='8', OMP_NUM_THREADS='8')
        start = time.monotonic()
        with (results / (kind + '_entrypoint.log')).open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            ws = None
            try:
                while time.monotonic() - start < 180:
                    if process.poll() is not None:
                        raise AssertionError(f'{kind} CLI exited before ready: {process.returncode}')
                    try:
                        ws = await connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES,
                                           ping_timeout=None, open_timeout=1)
                        break
                    except OSError:
                        await asyncio.sleep(.25)
                assert ws is not None, 'CLI readiness timeout'
                md = wire_unpack(await asyncio.wait_for(ws.recv(), 10))
                assert md == expected
                c = Client(ws, md, 'entrypoint-smoke-' + kind)
                await c.reset('episode-a', 42)
                validator = SimpleNamespace(lo=np.asarray(track['action_lower'], dtype='<f4'), hi=np.asarray(track['action_upper'], dtype='<f4'))
                a, _ = await c.infer(obs[0], validator)
                await c.reset('episode-b', 42)
                b, _ = await c.infer(obs[0], validator)
                np.testing.assert_array_equal(a['actions'], b['actions'])
                report['models'][kind] = dict(passed=True, startup_and_checks_s=time.monotonic() - start,
                    metadata_identity_matched=True, repeated_reset_same_actions=True, shape=list(a['actions'].shape))
            finally:
                if ws is not None:
                    await ws.close()
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
        report['models'][kind]['process_stopped'] = process.poll() is not None
    write(results / 'entrypoint_smoke.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', required=True, type=Path)
    asyncio.run(main(ap.parse_args().results))
