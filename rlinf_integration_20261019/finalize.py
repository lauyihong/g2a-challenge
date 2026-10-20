"""Summarize measured outcomes and immutable artifacts, without promotion."""
from common import *
import subprocess
import numpy as np

def read(name):
    return json.loads((HERE/'reports'/name).read_text())
conversion=read('conversion.json')
inverse=read('inverse_mapping.json')
inputs=read('input_equivalence.json')
bridge=read('protocol_bridge.json')
fp32=read('torch_float32_gelu_tanh.json')
core=read('policy_core.json')
assert inverse['passed'] and inputs['passed'] and bridge['passed'] and fp32['passed'] and core['passed']
assert len(fp32['cases'])==4
assert conversion['source_unchanged'] and conversion['strict_model_load'] and conversion['serialization_exact']
source_ok=all(sha(CHECKPOINT/p)==h for p,h in conversion['source_hashes'].items())
service_ok=all(sha(p)==h for p,h in bridge['source_sha256'].items())
assert source_ok and service_ok
assert sha(HERE/'models/mt30000/model.safetensors')==conversion['model_sha256']
assert subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()==PIN
assert not subprocess.check_output(['git','-C',str(SRC),'status','--porcelain'],text=True).strip()
units=['tower-minimal-policy','tower-task123-mt-camfix','tower-task32-v4-e1hc','tower-task32-v4-e2hc',
       'tower-task32-gateway','tower-task32-tunnel','tower-minimal-tunnel']
services={u:subprocess.check_output(['systemctl','show',u,'-p','ActiveState','-p','MainPID',
    '-p','ExecMainStartTimestamp'],text=True).strip() for u in units}
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
    '--format=csv,noheader,nounits'],text=True).strip()
metrics={}
for mode in ['step1','step10']:
    metrics[mode]={k:max(c['metrics'][mode][k] for c in fp32['cases'])
        for k in ['max_abs','rmse','joint_max_abs_rad','gripper_max_abs_m']}
bf16={}
for variant in ['upstream','gelu_tanh','jax_bf16_norms_v1']:
    p=HERE/f'reports/torch_bfloat16_{variant}.json'
    if p.exists():
        r=json.loads(p.read_text())
        bf16[variant]={'passed':r.get('passed',False),'cases':r['cases']}
report=dict(completed_utc=now(),rlinf_pin=PIN,source_run=str(RUN),source_step=30000,
    weights_verified=True,input_equivalence=True,protocol_bridge_static=True,
    fp32_equivalence=True,fp32_cases=4,fp32_comparisons=8,fp32_worst_case=metrics,
    bf16=bf16,source_checkpoint_unchanged=source_ok,source_service_files_unchanged=service_ok,
    rlinf_vendor_unchanged=True,model_sha256=conversion['model_sha256'],
    deployment_approved=False,full_rlinf_runtime_executed=False,v007_simulation_executed=False,
    rl_training_executed=False,official_endpoints_probed=False,gpu_used=False,
    services_at_completion=services,gpu_compute_processes_at_completion=gpu,
    evidence_limits=['4 train-only fixed observations; not all observations or closed-loop behavior',
       'CPU checks only; target GPU numerical parity/latency not tested',
       'Independent FP32 core uses named GELU compatibility patch',
       'BF16 variants are separate gates, not implied by FP32 success',
       'v007 bridge is static only; full reset/rollout/worker integration remains a later stage'])
write_report('summary.json',report)
manifest={'utc':now(),'pin':PIN,'model_sha256':conversion['model_sha256'],
    'actor_input_keys':inputs['input_keys'],'deployment_approved':False,
    'files':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and (p.parent==HERE or p.parent==HERE/'reports' or p.parent==HERE/'history')
        and p.suffix in ['.py','.sh','.md','.json'] and p.name!='artifact_manifest.json'}}
write_report('artifact_manifest.json',manifest)
print(json.dumps({'fp32_worst_case':metrics,'bf16_passed':{k:v['passed'] for k,v in bf16.items()},
    'source_unchanged':source_ok and service_ok,'deployment_approved':False},indent=2))
