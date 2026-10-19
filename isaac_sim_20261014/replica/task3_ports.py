import sys,pathlib,json,datetime
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'reference/protocol'))
from tower_protocol import unpack,MAX_BYTES
from websockets.sync.client import connect
rows=[]
for port,expected in [(18787,'pi05v2_A_long_s42_20261013.final'),(18788,'task32-pi05-G15000events-hold100-v1'),(18789,'task32-pi05-G15000events-v1')]:
 try:
  with connect(f'ws://127.0.0.1:{port}',max_size=MAX_BYTES,open_timeout=10) as ws:
   md=unpack(ws.recv(timeout=10));pid=md['policy_id'];assert pid==expected
  rows.append(dict(port=port,expected=expected,policy_id=pid,matched=True))
 except Exception as exc:rows.append(dict(port=port,expected=expected,error=repr(exc),matched=False))
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=rows,metadata_only=True)
(R/'results/task3_ports.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
