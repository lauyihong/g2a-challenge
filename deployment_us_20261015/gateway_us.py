"""Path-protected WebSocket relay for the US copy of the G42+hold endpoint (MIT machine), 2026-10-15.

Same relay behaviour as the Aliyun gateway (deployment/task32_20261012/gateway.py): one secret path per model, a
connection limit per route, X-Tower-* headers forwarded, close codes passed through when they may be sent on the wire
(1005/1006/1015 are reserved and become 1011). Added: a timestamped JSON line per connection with the UTC open/close
times, which side ended first, both close codes and reasons, byte counts, the X-Tower-* headers, and every refused
request (404 / 503), so that a dropped evaluation episode can be attributed.
Routes come from $TE/private/routes.json (mode 600; never printed): {"name": {"path": "/policy/<name>/<secret>",
"backend": "ws://127.0.0.1:PORT", "max_connections": 12}}.
"""
import os
import json
import time
import asyncio
import secrets
import datetime
from pathlib import Path
from http import HTTPStatus
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

TE = Path(os.environ.get('TE', str(Path.home() / 'tower_endpoint')))
ROUTES = json.loads((TE / 'private/routes.json').read_text())
PORT = int(os.environ.get('GATEWAY_PORT', '19107'))
LIMIT = 64 * 1024 * 1024
SENDABLE = {1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014}
HEADERS = ['X-Tower-Task-Variant', 'X-Tower-Track-Version', 'X-Tower-Evaluation-Version']
COUNTS = {k: 0 for k in ROUTES}
SEQ = iter(range(1, 10**9))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def log(**kw):
    print(json.dumps(dict(t=now(), **kw)), flush=True)


def route(path):
    for name, entry in ROUTES.items():
        if secrets.compare_digest(path, entry['path']):
            return name, entry
    return None, None


async def request(connection, req):
    name, entry = route(req.path)
    if not entry:
        log(event='refused', status=404)
        return connection.respond(HTTPStatus.NOT_FOUND, 'Not Found\n')
    if COUNTS[name] >= entry.get('max_connections', 12):
        log(event='refused', status=503, model=name, open=COUNTS[name])
        return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, 'Busy\n')


async def handler(ws):
    name, entry = route(ws.request.path)
    conn = next(SEQ)
    COUNTS[name] += 1
    hdr = {k: ws.request.headers[k] for k in HEADERS if k in ws.request.headers}
    t0 = time.monotonic()
    log(event='open', conn=conn, model=name, headers=hdr, open=COUNTS[name])
    stats = dict(received=0, sent=0, messages_in=0, messages_out=0, first_end=None)

    async def forward(source, destination, inbound, label):
        try:
            async for message in source:
                await destination.send(message)
                if inbound:
                    stats['received'] += len(message); stats['messages_in'] += 1
                else:
                    stats['sent'] += len(message); stats['messages_out'] += 1
        except ConnectionClosed:
            pass
        finally:
            if stats['first_end'] is None:
                stats['first_end'] = label
            code = source.close_code if source.close_code in SENDABLE else 1011
            await destination.close(code=code)

    backend = None
    try:
        async with connect(entry['backend'], additional_headers=hdr, compression=None, max_size=LIMIT,
                           ping_timeout=None, open_timeout=8) as backend:
            await asyncio.gather(forward(ws, backend, True, 'worker'), forward(backend, ws, False, 'backend'))
    except Exception as exc:
        log(event='error', conn=conn, model=name, error_type=type(exc).__name__, error=str(exc)[:200])
        await ws.close(code=1011)
    finally:
        COUNTS[name] -= 1
        log(event='closed', conn=conn, model=name, seconds=round(time.monotonic() - t0, 1), first_end=stats['first_end'],
            worker_close_code=ws.close_code, worker_close_reason=ws.close_reason,
            backend_close_code=backend.close_code if backend else None,
            backend_close_reason=backend.close_reason if backend else None,
            received_bytes=stats['received'], sent_bytes=stats['sent'],
            messages_in=stats['messages_in'], messages_out=stats['messages_out'])


async def main():
    async with serve(handler, '127.0.0.1', PORT, process_request=request, compression=None, max_size=LIMIT,
                     ping_timeout=None):
        log(event='ready', port=PORT, routes=sorted(ROUTES))
        await asyncio.Future()


asyncio.run(main())
