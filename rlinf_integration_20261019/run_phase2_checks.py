"""Sequential bounded CPU follow-up; failed numerical gates remain failed."""
from common import *
import subprocess
import time
deadline=time.monotonic()+1800
while subprocess.run(['systemctl','is-active','--quiet','tower-rlinf-jax-bf16-v2-20261019']).returncode==0:
    if time.monotonic()>deadline:raise TimeoutError('reference did not finish')
    time.sleep(5)
assert (HERE/'fixtures/v2/jax_bfloat16_case3.npz').exists(),'incomplete reference'
report={'utc':now(),'steps':[]}
for name,argv in [('bf16_four_cases',['compare_restored_four_cases.py','--cases','4']),('websocket',['check_websocket.py'])]:
    print('START',name,now(),flush=True)
    with (HERE/f'reports/{name}_v2.log').open('x') as out:
        p=subprocess.run([sys.executable,'-u',*argv],cwd=HERE,stdout=out,stderr=subprocess.STDOUT,timeout=1800)
    report['steps'].append({'name':name,'exit_code':p.returncode,'utc':now()})
    write_report('v2/execution.json',report)
    if p.returncode:raise RuntimeError(f'{name}: exit {p.returncode}; inspect log')
report['completed_utc']=now();write_report('v2/execution.json',report)
