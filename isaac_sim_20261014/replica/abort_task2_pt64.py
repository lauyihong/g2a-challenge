"""Stop ONLY our stalled PT64 benchmark, preserving its partial evidence."""
import datetime,json,os,pathlib,signal
pid=56615;p=pathlib.Path(f'/proc/{pid}/cmdline');cmd=p.read_bytes().split(b'\0')
assert b'benchmark_render.py' in cmd and b'task2_accept_pt64' in cmd and b'--gpu' in cmd and cmd[cmd.index(b'--gpu')+1]==b'1'
assert b'closed_loop.py' not in cmd and b'replica_A_final_s0_000046' not in cmd
out=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results/task2_accept_pt64')
(out/'ABORTED.json').write_text(json.dumps(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=pid,
 reason='No progress for several minutes during second scene after 16s; GPU1 idle. External nonblocking Python stack read denied by container. Preserve partial first-scene success; retry separate processes with in-process timeout trace.',accepted=False),indent=2))
os.kill(pid,signal.SIGTERM)
print('Stopped only task2_accept_pt64 PID',pid)
