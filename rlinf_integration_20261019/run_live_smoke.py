"""Own only this task's CPU server/tunnel; bounded and cleaned on every exit."""
from common import *
import subprocess,time,shlex
HOST='root@connect.westd.seetacloud.com'
SSH=['ssh','-p','17157','-i','/root/.ssh/id_ed25519','-o','BatchMode=yes','-o','ConnectTimeout=20']
REMOTE='/root/autodl-tmp/tower_sim/rlinf_integration_20261019'
report={'started_utc':now(),'status':'running'};server=tunnel=None
try:
    subprocess.run([*SSH,HOST,'mkdir '+shlex.quote(REMOTE)],check=True,timeout=30)
    subprocess.run(['scp','-P','17157','-i','/root/.ssh/id_ed25519',str(HERE/'run_v007_smoke.py'),HOST+':'+REMOTE+'/'],check=True,timeout=60)
    subprocess.run(['scp','-P','17157','-i','/root/.ssh/id_ed25519',str(HERE/'reports/v3/sim_preflight.json'),HOST+':'+REMOTE+'/'],check=True,timeout=60)
    with (HERE/'reports/v3/live_server.log').open('x') as log:
        server=subprocess.Popen([sys.executable,'-u',str(HERE/'serve_engineering.py'),'--seconds','900'],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
    ready=HERE/'reports/v3/live_ready.json';deadline=time.monotonic()+180
    while not ready.exists():
        if server.poll() is not None:raise RuntimeError('CPU server exited before ready')
        if time.monotonic()>deadline:raise TimeoutError('CPU server initialization')
        time.sleep(2)
    data=json.loads(ready.read_text());port=data['port'];pid=data['manifest']['policy_id']
    with (HERE/'reports/v3/live_tunnel.log').open('x') as log:
        tunnel=subprocess.Popen([*SSH,'-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-N','-R',f'127.0.0.1:19419:127.0.0.1:{port}',HOST],stdout=log,stderr=subprocess.STDOUT)
    time.sleep(2)
    if tunnel.poll() is not None:raise RuntimeError('Independent tunnel failed')
    report.update(cpu_server_pid=server.pid,tunnel_pid=tunnel.pid,policy_id=pid,local_port=port,remote_port=19419)
    write_report('v3/live_execution.json',report)
    cmd=['timeout','-k','15','900','bash','/root/autodl-tmp/tower_sim/precision_20261019/devset/isaac_run.sh',REMOTE+'/isaac.log','840',REMOTE+'/run_v007_smoke.py','--expected-policy-id',pid]
    print('SIM_START',now(),flush=True)
    r=subprocess.run([*SSH,HOST,shlex.join(cmd)],timeout=930)
    report['sim_exit_code']=r.returncode
    subprocess.run(['scp','-P','17157','-i','/root/.ssh/id_ed25519',HOST+':'+REMOTE+'/smoke_record.json',str(HERE/'reports/v3/smoke_record.json')],check=True,timeout=60)
    if r.returncode:raise RuntimeError(f'simulator wrapper exit {r.returncode}')
    rec=json.loads((HERE/'reports/v3/smoke_record.json').read_text());assert rec['status']=='passed'
    report['status']='passed'
except BaseException as e:
    report.update(status='failed',error=repr(e));raise
finally:
    for proc in [tunnel,server]:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=15)
    report.update(finished_utc=now(),own_processes_stopped=all(p is None or p.poll() is not None for p in [server,tunnel]))
    write_report('v3/live_execution.json',report)
