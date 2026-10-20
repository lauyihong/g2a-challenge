"""Follow up only on identified precision differences; run sequentially on CPU."""
from common import *
import subprocess
import time
while subprocess.run(['systemctl','is-active','--quiet','tower-rlinf-verify-20261019']).returncode==0:
    time.sleep(3)
report={'started_utc':now(),'steps':[]}
def run(name,args):
    print('START',name,now(),flush=True)
    with (HERE/f'reports/{name}.log').open('w') as f:
        p=subprocess.run([sys.executable,'-u',*args],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    report['steps'].append({'name':name,'returncode':p.returncode,'utc':now()})
    write_report('followup_execution.json',report)
    return p.returncode
run('torch_bfloat16_jax_bf16_norms_v1',['compare_torch.py','--dtype','bfloat16','--variant','jax_bf16_norms_v1','--cases','1'])
path=HERE/'reports/torch_bfloat16_jax_bf16_norms_v1.json'
if path.exists() and json.loads(path.read_text()).get('passed'):
    run('jax_bfloat16_expanded',['reference_jax.py','--dtype','bfloat16','--cases','4'])
    run('torch_bfloat16_jax_bf16_norms_v1_expanded',['compare_torch.py','--dtype','bfloat16','--variant','jax_bf16_norms_v1','--cases','4'])
run('policy_core',['check_policy_core.py'])
report['completed_utc']=now()
write_report('followup_execution.json',report)
