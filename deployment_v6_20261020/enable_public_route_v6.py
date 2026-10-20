"""Expose one v6 (serve_v6, mean8) model server through the existing path-protected gateway. Adds one route; removes nothing.
usage (by the user, on the server):
  /nvme4/tower-challenge-training/.venv/bin/python /nvme4/tower-challenge-training/deployment/task32_v6_20261020/enable_public_route_v6.py \
      --confirm-no-pending-evaluations [pi05-e1m8 | pi05-e6m8 | pi05-auxm8]
    pi05-e1m8 (default): 127.0.0.1:9214  pi05-e6m8: 127.0.0.1:9215  pi05-auxm8: 127.0.0.1:9216 (serve_v6.py mean8, camfix, hold100)
  One route per run; to add two, run it twice at least 2 minutes apart.
  add --rollback to remove that one route again.
Run it only after checking on the website that no evaluation of ANY model behind this gateway is queued, checking or
running, and that no failed evaluation still awaits a Retry: restarting the gateway drops every open connection, and an
idle gateway does not prove that nothing is queued. Steps, stopping before any change if a check fails:
  1. the model server answers with the expected policy_id and the pinned artifact_identity, and no other client is
     connected to it;
  2. the Quick Tunnel is running and its hostname equals the one in the private sheet; the gateway is serving, has no
     open connection (twice, 5 s apart) and closed no connection in the last 120 s; baseline greeting of every existing
     route's backend;
  3. if the route is already present (same backend and policy_id) and answers through the gateway with the pinned
     identity, routes.json is not written and nothing is restarted; otherwise routes.json gets the route (reusing this
     route's earlier secret path if one was issued), atomic replace, backup once, restart ONLY tower-task32-gateway (the
     tunnel keeps running: hostname and all existing URLs stay the same), wait until it listens;
  4. every route is opened once through 127.0.0.1:9107 (greeting only) and compared with the baseline;
  5. only if the new route answers: its URL goes to the private files (mode 600, rewritten only if changed; the
     submission sheet is appended to once per URL). No secret is printed.
  The script's own checks go through the gateway, so a rerun within 2 minutes is refused by the 120 s rule; wait.
--rollback: skips the model, tunnel and sheet checks; if the gateway is serving it must be idle (same checks), if it is
  down nothing can be interrupted; removes only this route, restarts the gateway, checks the other routes.
Exit codes: 0 done; 1 nothing changed; 2 bad arguments (nothing changed); 3 a check failed after routes.json or the
gateway changed (read the message); 4 gateway restart failed or the gateway does not listen.
"""
import argparse
import asyncio
import json
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import time
os.umask(0o077)
B = pathlib.Path('/nvme4/tower-challenge-training')
D = B / 'deployment/task32_20261012'
PRIV = D / 'private'
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import unpack
from websockets.asyncio.client import connect
run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
E2 = 'pi0.5 E2 = G42 continued 7500 steps with place/release sampling x3 (gripper-event phase input, done-hold 100)'
E1 = 'pi0.5 E1 = G42 continued 7500 steps at peak lr 5e-6 (gripper-event phase input, done-hold 100)'
CAMFIX = 'training camera orientation (static cameras rotated 180 deg)'
MODELS = {}
# Endpoints started 2026-10-20 by deployment/task32_v6_20261020/run_serve6_prod.sh (serve_v6.py, mean8, hold100, camfix).
# The pinned identity is read from each server's frozen manifest (written once at first start, refused if it changes).
_E5 = B / 'evaluation/precision_20261019/e5/serve'
for _key, _port, _pid, _note in [
        ('pi05-e1m8', 9214, 'task32-pi05-E1cont7500-mean8-hold100-camfix-v1', 'pi0.5 E1, inference mean of 8 flow samples'),
        ('pi05-e6m8', 9215, 'task32-pi05-E6relabel-mean8-hold100-camfix-v1', 'pi0.5 E6 = E1 recipe on goal-corrected release labels, mean8'),
        ('pi05-auxm8', 9216, 'task32-pi05-AUXsrc-mean8-hold100-camfix-v1', 'pi0.5 AUX-src = E1 recipe + source-offset auxiliary head (not shipped), mean8')]:
    _m = _E5 / f'{_key}_manifest.json'
    _ident = json.loads(_m.read_text())['artifact_identity'] if _m.exists() else None
    MODELS[_key] = (_port, _pid, _ident, f'{_note}, done-hold 100, {CAMFIX}')
SCRIPT = f'{sys.executable} {pathlib.Path(__file__).resolve()} --confirm-no-pending-evaluations'
ROUTES_PATH = PRIV / 'routes.json'
BACKUP = PRIV / 'routes.before_v6_20261020.json'
WAIT = 'wait at least 2 minutes before rerunning (this script\'s own checks refresh gateway.log)'


def stop(msg, code=1):
    print(('NOT CHANGED: ' if code == 1 else 'FAILED: ') + msg, flush=True)
    sys.exit(code)


async def greeting(url):
    async with connect(url, compression=None, max_size=64 * 1024 * 1024, open_timeout=10) as ws:
        return unpack(await asyncio.wait_for(ws.recv(), 10))


def greet(url):
    try:
        return asyncio.run(greeting(url))
    except Exception as exc:
        return exc


def ss_count(*args):
    """Number of sockets ss lists; raises if ss itself fails (never treat an error as 'idle')."""
    p = subprocess.run(['ss', '-H', *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError('ss failed: ' + p.stderr.strip()[:200])
    return sum(1 for line in p.stdout.splitlines() if line.strip())


def established(port):
    return ss_count('-tn', 'state', 'established', f'( sport = :{port} )')


def gateway_serving():
    return run('systemctl is-active tower-task32-gateway') == 'active' and ss_count('-ltn', '( sport = :9107 )') > 0


def atomic_write(path, text, like=None):
    try:
        if path.is_file() and path.read_bytes() == text.encode():
            return
    except OSError:
        pass
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    if like is not None:
        shutil.copymode(like, tmp)
    os.replace(tmp, path)


def manual_restore(key):
    return (f'To undo the route (works while the gateway is down): {SCRIPT} --rollback {key}. Manual alternative: remove the '
            f'"{key}" entry from {ROUTES_PATH} and run "systemctl restart tower-task32-gateway" ({BACKUP} is the routes '
            f'file from before the first v4 run; copying it back also removes any other v4 route).')


def restart_gateway(key, rollback=False):
    restore = (f'routes.json no longer contains "{key}"; fix the gateway (systemctl status tower-task32-gateway) and run '
               f'"systemctl restart tower-task32-gateway".') if rollback else manual_restore(key)
    if subprocess.run('systemctl restart tower-task32-gateway', shell=True).returncode != 0:
        stop('GATEWAY RESTART FAILED. Check "systemctl status tower-task32-gateway". ' + restore, 4)
    for _ in range(40):
        time.sleep(0.5)
        try:
            if gateway_serving():
                return
        except RuntimeError:
            pass
    stop('GATEWAY NOT LISTENING AFTER RESTART. Check "systemctl status tower-task32-gateway". ' + restore, 4)


def check_route(entry, identity=None):
    g = greet('ws://127.0.0.1:9107' + entry['path'])
    if isinstance(g, Exception):
        return 'FAIL ' + type(g).__name__
    if entry.get('policy_id') not in (None, g.get('policy_id')) or (identity and g.get('artifact_identity') != identity):
        return 'WRONG_MODEL'
    return 'OK'


def idle_checks():
    if established(9107):
        stop('the gateway has open connections; run again when no evaluation is in progress')
    age = time.time() - (D / 'gateway.log').stat().st_mtime
    if age < 120:
        stop(f'the gateway closed a connection {age:.0f} s ago (an evaluation may be between episodes, or this script ran '
             f'recently); {WAIT}')


def baseline_of(routes):
    out = {}
    for name, entry in sorted(routes.items()):
        g = greet(entry['backend'])
        if isinstance(g, Exception):
            out[name] = 'FAIL ' + type(g).__name__
        else:
            out[name] = 'OK' if entry.get('policy_id') in (None, g.get('policy_id')) else 'WRONG_MODEL'
    return out


ap = argparse.ArgumentParser()
ap.add_argument('key', nargs='?', default='pi05-e1m8', choices=sorted(MODELS))
ap.add_argument('--confirm-no-pending-evaluations', action='store_true')
ap.add_argument('--rollback', action='store_true', help='remove this route again')
args = ap.parse_args()
if not args.confirm_no_pending_evaluations:
    stop('check the website first (no queued/checking/running evaluation of any model behind this gateway, no failed '
         'evaluation awaiting Retry), then rerun with --confirm-no-pending-evaluations')
KEY = args.key
PORT, PID, IDENTITY, NOTE = MODELS[KEY]
import fcntl
_lock = open(PRIV / '.enable_public_route_v4.lock', 'w')
try:
    fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    stop('another run of this script is in progress')
routes = json.loads(ROUTES_PATH.read_text())
PATH_RE = r'/policy/' + re.escape(KEY) + r'/[A-Za-z0-9_-]{20,}'

try:
    # ---------------- rollback ----------------
    if args.rollback:
        if KEY not in routes:
            stop(f'route {KEY} is not present')
        serving = gateway_serving()
        listening = ss_count('-ltn', '( sport = :9107 )') > 0
        if established(9107):
            stop('the gateway has open connections; run again when no evaluation is in progress')
        if listening:   # the 120 s rule only matters while something can accept connections (not in a crash loop)
            idle_checks()
        baseline = baseline_of({k: v for k, v in routes.items() if k != KEY})
        time.sleep(5)
        if established(9107):
            stop('the gateway has open connections; run again when no evaluation is in progress')
        new = {k: v for k, v in routes.items() if k != KEY}
        atomic_write(ROUTES_PATH, json.dumps(new, indent=2), like=ROUTES_PATH)
        restart_gateway(KEY, rollback=True)
        checks = {name: check_route(entry) for name, entry in sorted(new.items())}
        print('BASELINE', baseline, '\nROUTE_CHECKS', checks, flush=True)
        regressed = [n for n in checks if baseline.get(n) == 'OK' and checks[n] != 'OK']
        print('ROUTE_REMOVED', KEY, '| routes', sorted(new), '| was serving before', serving, '| regressed', regressed,
              '| tunnel', run('systemctl show tower-task32-tunnel -p NRestarts'), flush=True)
        print(f'Note: the URL of {KEY} in the private sheet is offline until the route is enabled again; enabling it again '
              f'reuses the same secret path. {WAIT}.', flush=True)
        sys.exit(3 if regressed else 0)

    # ---------------- 1. the model server ----------------
    md = greet(f'ws://127.0.0.1:{PORT}')
    if isinstance(md, Exception):
        stop(f'no greeting from 127.0.0.1:{PORT} ({type(md).__name__})')
    if md.get('policy_id') != PID or md.get('artifact_identity') != IDENTITY:
        stop(f'model server on {PORT} is not {PID} with the pinned identity')
    if established(PORT):
        stop(f'another client is connected to the model server on {PORT} (a replica test, or an evaluation already running '
             f'through the gateway); stop it or wait')
    def plain(o):
        if isinstance(o, dict):
            return {str(k): plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [plain(v) for v in o]
        if hasattr(o, 'tolist'):
            return o.tolist()
        return o if isinstance(o, (str, int, float, bool, type(None))) else str(o)
    metadata = plain(md)
    json.dumps(metadata)

    # ---------------- 2. tunnel, idle gateway, baseline ----------------
    sheet_path = PRIV / 'SUBMISSION_PRIVATE.txt'
    sheet = sheet_path.read_text()
    hosts = set(re.findall(r'wss://([a-z0-9.-]+)/', sheet))
    tunnel_hosts = re.findall(r'https://([a-z0-9-]+\.trycloudflare\.com)', (D / 'tunnel.log').read_text(errors='replace'))
    if run('systemctl is-active tower-task32-tunnel') != 'active':
        stop('the Quick Tunnel unit is not active')
    if len(hosts) != 1 or not tunnel_hosts or tunnel_hosts[-1].startswith('api.') or tunnel_hosts[-1] not in hosts:
        stop('the private sheet hostname does not match the running Quick Tunnel')
    host = tunnel_hosts[-1]
    if not gateway_serving():
        stop('the gateway is not serving on 127.0.0.1:9107; fix it first')
    idle_checks()
    if KEY in routes and (routes[KEY].get('backend') != f'ws://127.0.0.1:{PORT}' or routes[KEY].get('policy_id') != PID
                          or not re.fullmatch(PATH_RE, str(routes[KEY].get('path', '')))):
        stop(f'routes.json already has a "{KEY}" entry with a different backend, policy_id or path; inspect it by hand')
    baseline = baseline_of(routes)
    time.sleep(5)
    if established(9107):
        stop('the gateway has open connections; run again when no evaluation is in progress')
except RuntimeError as exc:   # ss failed before anything changed
    stop(str(exc))

# ---------------- 3. route + restart ----------------
restarted = added = False
if not (KEY in routes and check_route(routes[KEY], IDENTITY) == 'OK'):
    if KEY not in routes:
        path = None
        try:   # reuse the secret path issued earlier for this route (keeps every private file consistent)
            old_url = json.loads((PRIV / f'public_probe_config_v4_{KEY}.json').read_text()).get(KEY, {}).get('url', '')
            m = re.match(r'wss://[^/]+(' + PATH_RE + r')$', old_url) if isinstance(old_url, str) else None
            path = m.group(1) if m else None
        except (OSError, ValueError, AttributeError, TypeError):
            path = None
        if not BACKUP.exists():   # one copy of the routes file from before the first v4 change
            shutil.copy2(ROUTES_PATH, BACKUP)
        others = dict(routes)
        routes[KEY] = dict(path=path or f'/policy/{KEY}/' + secrets.token_urlsafe(32), backend=f'ws://127.0.0.1:{PORT}', policy_id=PID, max_connections=12)
        atomic_write(ROUTES_PATH, json.dumps(routes, indent=2), like=ROUTES_PATH)
        added = True
        check = json.loads(ROUTES_PATH.read_text())
        if {k: v for k, v in check.items() if k != KEY} != others:
            stop(f'routes.json self-check failed after writing (the gateway was NOT restarted). ' + manual_restore(KEY), 3)
    restart_gateway(KEY)
    restarted = True

try:
    # ---------------- 4. every route through the local gateway, against the baseline ----------------
    checks = {name: check_route(entry, IDENTITY if name == KEY else None) for name, entry in sorted(routes.items())}
    print('BASELINE', baseline, '\nROUTE_CHECKS', checks, flush=True)
    regressed = [n for n in checks if n != KEY and baseline.get(n) == 'OK' and checks[n] != 'OK']
    preexisting = [n for n in checks if n != KEY and baseline.get(n) != 'OK']
    if checks[KEY] != 'OK' or regressed:
        hint = manual_restore(KEY) if (restarted or added) else 'routes.json was not changed and the gateway was not restarted.'
        stop(f'new route: {checks[KEY]}; routes that worked before and fail now: {regressed}. Nothing was written to the '
             f'private files. {hint} {WAIT}.', 3)

    # ---------------- 5. private files (only for a verified route) ----------------
    url = f'wss://{host}{routes[KEY]["path"]}'
    block = ['', f'Added 2026-10-16: {NOTE}; Task3-2 / 10 Hz only; keep the complete URL path.', '', f'Model name: {PID}',
             f'Model URL: {url}', '']
    atomic_write(PRIV / f'public_probe_config_v4_{KEY}.json', json.dumps({KEY: dict(url=url, metadata=metadata)}, indent=2))
    atomic_write(PRIV / f'V6_MODELS_PRIVATE_{KEY}.txt', '\n'.join(block) + '\n')
    if url not in sheet:
        if PID in sheet:
            block[1] += ' This URL replaces any earlier URL listed for this model name.'
        with open(sheet_path, 'a') as f:
            f.write('\n'.join(block) + '\n')
except SystemExit:
    raise
except Exception as exc:
    stop(f'unexpected {type(exc).__name__} after the gateway step (restarted {restarted}); the private files may be '
         f'incomplete. {manual_restore(KEY)}', 3)
print('ROUTES_ENABLED', sorted(routes), '| gateway', run('systemctl is-active tower-task32-gateway'), '| restarted', restarted,
      '| pre-existing backend failures', preexisting, '| tunnel', run('systemctl show tower-task32-tunnel -p NRestarts'), flush=True)
print(f'Copy the "{KEY}" block from {PRIV}/V6_MODELS_PRIVATE_{KEY}.txt into the local sheet without printing it. {WAIT}.', flush=True)
