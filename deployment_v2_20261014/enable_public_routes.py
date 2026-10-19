"""Expose the three pi0.5 v2 model servers through the existing path-protected gateway.

Run once on the server by the user. What it changes:
  1. backs up gateway.py and private/routes.json (never overwrites an existing backup);
  2. gateway.py: the per-route connection limit becomes configurable (existing routes keep 4);
  3. private/routes.json: adds three routes with fresh random secret paths (existing routes untouched);
  4. restarts ONLY tower-task32-gateway, and only if no connection is open (the tunnel keeps running,
     so the public hostname and the two existing URLs stay the same);
  5. writes the new URLs to the private sheet files (mode 600). No secret is printed.
"""
import json
import re
import secrets
import shutil
import subprocess
import sys
import time
import asyncio
import pathlib

B = pathlib.Path('/nvme4/tower-challenge-training')
D = B / 'deployment/task32_20261012'
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import unpack
from websockets.asyncio.client import connect

run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
NEW = {'pi05-a15k': (9205, 'task32-pi05-A15000-v1'), 'pi05-y30k': (9206, 'task32-pi05-Y30000-v1'),
       'pi05-z30k-ema': (9207, 'task32-pi05-Z30000ema-v1')}


async def greeting(port):
    async with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=64 * 1024 * 1024) as ws:
        return unpack(await ws.recv())


# The model servers must already be up locally.
for key, (port, pid) in NEW.items():
    assert asyncio.run(greeting(port))['policy_id'] == pid, key
for src, dst in [(D / 'gateway.py', D / 'gateway.py.before_v2_20261014'), (D / 'private/routes.json', D / 'private/routes.before_v2_20261014.json')]:
    if not dst.exists():
        shutil.copy2(src, dst)
code = (D / 'gateway.py').read_text()
old, new = "if COUNTS[name]>=4:", "if COUNTS[name]>=entry.get('max_connections',4):"
if new not in code:
    assert code.count(old) == 1, 'gateway.py is not in the expected form'
    (D / 'gateway.py').write_text(code.replace(old, new))
routes = json.loads((D / 'private/routes.json').read_text())
for key, (port, pid) in NEW.items():
    if key not in routes:
        routes[key] = dict(path=f'/policy/{key}/' + secrets.token_urlsafe(32), backend=f'ws://127.0.0.1:{port}', policy_id=pid, max_connections=12)
(D / 'private/routes.json').write_text(json.dumps(routes, indent=2))
assert run("ss -Htn state established '( sport = :9107 )' | wc -l") == '0', 'The gateway has live connections; run this again when no evaluation is in progress'
subprocess.run('systemctl restart tower-task32-gateway', shell=True, check=True)
time.sleep(3)
assert run('systemctl is-active tower-task32-gateway') == 'active'
sheet = (D / 'private/SUBMISSION_PRIVATE.txt').read_text()
host = re.search(r'wss://([a-z0-9.-]+)/', sheet).group(1)
config, block = {}, ['', 'Added 2026-10-14: pi0.5 v2 checkpoints, Task3-2 / 10 Hz only; keep the complete URL path.', '']
for key, (port, pid) in NEW.items():
    md = asyncio.run(greeting(port))
    url = f'wss://{host}{routes[key]["path"]}'
    config[key] = dict(url=url, metadata=json.loads(json.dumps(md, default=lambda o: o.tolist())))
    block += [f'Model name: {pid}', f'Model URL: {url}', '']
for path, text in [(D / 'private/public_probe_config_v2.json', json.dumps(config, indent=2)), (D / 'private/V2_MODELS_PRIVATE.txt', '\n'.join(block) + '\n')]:
    path.write_text(text)
    path.chmod(0o600)
if 'task32-pi05-A15000-v1' not in sheet:
    (D / 'private/SUBMISSION_PRIVATE.txt').write_text(sheet.rstrip('\n') + '\n' + '\n'.join(block))
print('ROUTES_ENABLED', sorted(routes), '| gateway active | tunnel', run('systemctl show tower-task32-tunnel -p NRestarts'))
