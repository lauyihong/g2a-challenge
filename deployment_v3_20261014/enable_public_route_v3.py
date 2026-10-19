"""Expose a round-3 G42 model server through the existing path-protected gateway; drop the retired Y/Z routes.

usage: enable_public_route_v3.py [pi05-g42h | pi05-g42]   (default pi05-g42h = G42 + done-hold, port 9209)
Run once on the server by the user (only when no official evaluation is running). What it changes:
  1. backs up private/routes.json (never overwrites an existing backup);
  2. private/routes.json: adds the chosen route with a fresh random secret path, and removes the routes
     'pi05-y30k' and 'pi05-z30k-ema' (their servers were stopped on 2026-10-14 with the user's approval);
     every other route is untouched;
  3. restarts ONLY tower-task32-gateway, and only if no connection is open (the tunnel keeps running, so the
     public hostname and the existing URLs stay the same);
  4. writes the new URL to the private sheet files (mode 600). No secret is printed.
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
MODELS = {'pi05-g42h': (9209, 'task32-pi05-G15000events-hold100-v1'),   # recommended: G42 + done-hold post-processing
          'pi05-g42': (9208, 'task32-pi05-G15000events-v1')}            # G42 without post-processing
KEY = sys.argv[1] if len(sys.argv) > 1 else 'pi05-g42h'
PORT, PID = MODELS[KEY]
RETIRED = ['pi05-y30k', 'pi05-z30k-ema']


async def greeting(port):
    async with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=64 * 1024 * 1024) as ws:
        return unpack(await ws.recv())


md = asyncio.run(greeting(PORT))
assert md['policy_id'] == PID, md['policy_id']
backup = D / 'private/routes.before_v3_20261014.json'
if not backup.exists():
    shutil.copy2(D / 'private/routes.json', backup)
routes = json.loads((D / 'private/routes.json').read_text())
for key in RETIRED:
    routes.pop(key, None)
if KEY not in routes:
    routes[KEY] = dict(path=f'/policy/{KEY}/' + secrets.token_urlsafe(32), backend=f'ws://127.0.0.1:{PORT}', policy_id=PID, max_connections=12)
assert run("ss -Htn state established '( sport = :9107 )' | wc -l") == '0', 'The gateway has live connections; run this again when no evaluation is in progress'
(D / 'private/routes.json').write_text(json.dumps(routes, indent=2))
subprocess.run('systemctl restart tower-task32-gateway', shell=True, check=True)
time.sleep(3)
assert run('systemctl is-active tower-task32-gateway') == 'active'
sheet = (D / 'private/SUBMISSION_PRIVATE.txt').read_text()
host = re.search(r'wss://([a-z0-9.-]+)/', sheet).group(1)
url = f'wss://{host}{routes[KEY]["path"]}'
block = ['', f'Added 2026-10-14: pi0.5 round-3 G42 (gripper-event phase input{", done-hold 100" if KEY == "pi05-g42h" else ""}), Task3-2 / 10 Hz only; keep the complete URL path.',
         'Retired the same day: pi05-y30k, pi05-z30k-ema (servers stopped, routes removed).', '', f'Model name: {PID}', f'Model URL: {url}', '']
config = {KEY: dict(url=url, metadata=json.loads(json.dumps(md, default=lambda o: o.tolist())))}
for path, text in [(D / f'private/public_probe_config_v3_{KEY}.json', json.dumps(config, indent=2)), (D / f'private/V3_MODELS_PRIVATE_{KEY}.txt', '\n'.join(block) + '\n')]:
    path.write_text(text)
    path.chmod(0o600)
if PID not in sheet:
    (D / 'private/SUBMISSION_PRIVATE.txt').write_text(sheet.rstrip('\n') + '\n' + '\n'.join(block))
print('ROUTES_ENABLED', sorted(routes), '| gateway active | tunnel', run('systemctl show tower-task32-tunnel -p NRestarts'))
