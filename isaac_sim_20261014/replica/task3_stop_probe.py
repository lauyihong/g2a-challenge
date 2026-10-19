"""Stop only this task's short diagnostic if it has stalled; leave policy runs intact."""
import pathlib,os,signal,time,json,datetime
R=pathlib.Path(__file__).resolve().parent/'results';tag='task3_render_repeat_gpu1'
if (R/tag/'summary.json').exists():print('probe already completed');raise SystemExit
log=R/(tag+'.log');age=time.time()-log.stat().st_mtime
if age<120:print('probe log age',age,'below 120 s; not stopped');raise SystemExit
targets=[]
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
 try:a=p.read_bytes().split(b'\0')
 except OSError:continue
 if b'task3_render_repeat.sh' in a or (b'task3_render_repeat.py' in a and tag.encode() in a):targets.append(int(p.parent.name))
for pid in targets:
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pids=targets,reason='Short diagnostic stalled >120 s; stop only its launcher and current probe, preserving policy evaluations.',log_age_s=age)
(R/'task3_render_repeat_aborted.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
