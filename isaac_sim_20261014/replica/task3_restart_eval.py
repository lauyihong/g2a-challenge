"""Stop only the stalled Task3 v006 batch and its own processes; keep evidence."""
import pathlib,json,os,signal,time,datetime
R=pathlib.Path(__file__).resolve().parent/'results';targets=[]
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
 try:a=p.read_bytes().split(b'\0')
 except OSError:continue
 parent=b'task3_next.sh' in a or (b'batch_task3.py' in a and b'task3_A_v006_s0' in a)
 child=b'closed_loop_task3.py' in a and any(x.startswith(b'task3_A_v006_s0__') for x in a)
 if parent or child:targets.append((int(p.parent.name),'parent' if parent else 'child'))
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
for folder in R.glob('task3_A_v006_s0__*'):
 if folder.is_dir() and not (folder/'summary.json').exists():
  progress=json.loads((folder/'progress.json').read_text()) if (folder/'progress.json').exists() else {}
  (folder/'ABORTED.json').write_text(json.dumps(dict(utc=stamp,reason='Rendering capture degraded to ~50 s per request after concurrent short diagnostic. Restart only own batch; preserve partial requests. Not a completed 210s evaluation.',last_progress=progress),indent=2))
for kind in ['parent','child']:
 for pid,k in targets:
  if k==kind:
   try:os.kill(pid,signal.SIGTERM)
   except ProcessLookupError:pass
 time.sleep(1)
out=dict(utc=stamp,targets=targets,scope='Only Task3 next.sh, v006 batch manager and exact tagged closed_loop_task3 children. No policy server or other project process targeted.')
(R/'task3_restart_render.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
