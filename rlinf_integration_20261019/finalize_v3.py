"""Freeze third-phase evidence; retain every previous manifest and failed run."""
from common import *
import subprocess,socket
def read(n):return json.loads((HERE/'reports'/n).read_text())
prior={}
for name in ['artifact_manifest.json','v2/artifact_manifest.json']:
    manifest=read(name)
    for p,h in manifest['files'].items():
        assert sha(HERE/p)==h,p
        prior[p]=h
conversion=read('conversion.json');bridge=read('protocol_bridge.json')
assert all(sha(CHECKPOINT/p)==h for p,h in conversion['source_hashes'].items())
assert all(sha(p)==h for p,h in bridge['source_sha256'].items())
assert sha(HERE/'models/mt30000/model.safetensors')==conversion['model_sha256']
assert subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()==PIN
assert not subprocess.check_output(['git','-C',str(SRC),'status','--porcelain'],text=True).strip()
live=read('v3/live_execution.json');sim=read('v3/smoke_verification.json');parity=read('v3/live_fp32_equivalence.json')
chunks=read('v3/executed_chunks.json');assert chunks['passed'] and chunks['bit_exact']
assert live['own_processes_stopped'] and sim['status']=='passed' and parity['passed']
assert len(parity['cases'])==7 and sim['requests']==7
with socket.socket() as s:
    s.settimeout(2);assert s.connect_ex(('127.0.0.1',live['local_port']))!=0
for key in ['cpu_server_pid','tunnel_pid']:assert not pathlib.Path('/proc') .joinpath(str(live[key])).exists(),key
units=['tower-minimal-policy','tower-task123-mt-camfix','tower-task32-v4-e1hc','tower-task32-v4-e2hc',
       'tower-task32-gateway','tower-task32-tunnel','tower-minimal-tunnel']
services={u:subprocess.check_output(['systemctl','show',u,'-p','ActiveState','-p','MainPID','-p','ExecMainStartTimestamp'],text=True).strip() for u in units}
same=services==read('summary.json')['services_at_completion'];assert same
bf={name:read('v3/'+name+'.json') for name in ['bf16_fusion','bf16_vision_fusion']}
report={'utc':now(),'rlinf_pin':PIN,'phase':'weights, numerical equivalence and isolated FP32 simulator connectivity',
    'source_and_converted_weights_unchanged':True,'source_service_files_unchanged':True,'vendor_unchanged':True,
    'prior_artifacts_unchanged':len(prior),'prior_manifest_sha256':{n:sha(HERE/'reports'/n) for n in ['artifact_manifest.json','v2/artifact_manifest.json']},
    'fp32_live_equivalence_passed':True,'fp32_live_cases':7,
    'fp32_live_worst':{k:max(c['metrics'][k] for c in parity['cases']) for k in parity['cases'][0]['metrics']},
    'bf16_candidates':{name:{'passed':b['passed'],'cases':len(b['cases']),
        'worst_joint_max_abs_rad':{step:max(c['metrics'][step]['joint_max_abs_rad'] for c in b['cases']) for step in ['step1','step10']}} for name,b in bf.items()},
    'bf16_acceptance_limits_unchanged':read('v3/bf16_vision_fusion.json')['limits'],
    'simulator_engineering_check':sim,'executed_chunks':chunks,'orchestration_record':live,
    'orchestration_resolution':'Isaac app.close ended interpreter before wrapper finally; separate post-run process verified saved trajectory and source hashes. Original incomplete/failed records retained.',
    'temporary_policy_and_tunnel_closed':True,'services_same_pid_start_as_phase1':same,'services_at_completion':services,
    'gpu_used_for_model':False,'gpu_used_for_simulator':'AutoDL GPU0 only under existing Isaac lock',
    'training_server_gpu_used':False,'official_endpoints_probed':False,
    'full_rlinf_runtime_executed':False,'rl_training_executed':False,'production_release_ready':False,
    'limitations':['FP32 comparisons are finite train-only inputs, not all-input or BF16 production equivalence',
        'Ten-second connectivity is not a full episode or policy success evaluation',
        'CPU inference latency does not establish real-time target GPU performance',
        'Reward/critic, termination/truncation, RL gradients, optimizer and distributed actor/rollout remain unvalidated'],
    'next_gate':'Separate target-GPU precision/performance and production BF16 verification before any service replacement; RL training requires its own validated runtime and resource allocation'}
write_report('v3/summary.json',report)
files=[p for p in HERE.glob('*.py') if str(p.relative_to(HERE)) not in prior]
files+=list((HERE/'reports/v3').glob('*'))
files+=[HERE/'PHASE3_REPORT.md']
manifest={'utc':now(),'production_release_ready':False,'model_sha256':conversion['model_sha256'],
    'prior_manifest_sha256':report['prior_manifest_sha256'],
    'files':{str(p.relative_to(HERE)):sha(p) for p in sorted(files) if p.is_file() and p.name!='artifact_manifest.json'}}
write_report('v3/artifact_manifest.json',manifest)
print(json.dumps({'fp32_live_worst':report['fp32_live_worst'],'bf16':report['bf16_candidates'],
    'services_unchanged':same,'prior_artifacts_unchanged':len(prior),'new_artifacts':len(manifest['files'])}),flush=True)
