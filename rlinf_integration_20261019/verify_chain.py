"""Sequential CPU verification; preserve failures as evidence, never deploy."""
from common import *
import subprocess
import time

while subprocess.run(['systemctl','is-active','--quiet','tower-rlinf-jax-fp32-20261019']).returncode==0:
    time.sleep(5)
ref=json.loads((HERE/'reports/jax_float32.json').read_text())
assert ref.get('completed_utc') and len(ref['cases'])==4
steps = [
    ('inverse_mapping',['audit_mapping.py']),
    ('torch_float32_upstream',['compare_torch.py','--dtype','float32','--variant','upstream','--cases','1']),
    ('torch_float32_gelu_tanh',['compare_torch.py','--dtype','float32','--variant','gelu_tanh']),
    ('jax_bfloat16',['reference_jax.py','--dtype','bfloat16','--cases','1']),
    ('torch_bfloat16_upstream',['compare_torch.py','--dtype','bfloat16','--variant','upstream','--cases','1']),
    ('torch_bfloat16_gelu_tanh',['compare_torch.py','--dtype','bfloat16','--variant','gelu_tanh','--cases','1']),
]
report={'started_utc':now(),'steps':[],'gpu_used':False}
for name,args in steps:
    print('START',name,now(),flush=True)
    with (HERE/f'reports/{name}.log').open('w') as f:
        proc=subprocess.run([sys.executable,'-u',*args],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    report['steps'].append({'name':name,'returncode':proc.returncode,'completed_utc':now()})
    write_report('verification_execution.json',report)
    print('END',name,proc.returncode,flush=True)
report['completed_utc']=now()
write_report('verification_execution.json',report)
