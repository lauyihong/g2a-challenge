"""Record the second validation phase without overwriting first-phase evidence."""
from common import *
import subprocess

def read(name):return json.loads((HERE/'reports'/name).read_text())
initial=read('artifact_manifest.json')
original_artifacts={n:sha(HERE/n)==h for n,h in initial['files'].items()}
assert all(original_artifacts.values()),[n for n,ok in original_artifacts.items() if not ok]
conversion=read('conversion.json');bridge=read('protocol_bridge.json')
assert all(sha(CHECKPOINT/p)==h for p,h in conversion['source_hashes'].items())
assert all(sha(p)==h for p,h in bridge['source_sha256'].items())
assert sha(HERE/'models/mt30000/model.safetensors')==conversion['model_sha256']
assert subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()==PIN
assert not subprocess.check_output(['git','-C',str(SRC),'status','--porcelain'],text=True).strip()
bf=read('v2/bf16_restored_four_cases.json');ws=read('v2/websocket.json')
assert len(bf['cases'])==4 and ws['passed'] and ws['server_closed']
units=['tower-minimal-policy','tower-task123-mt-camfix','tower-task32-v4-e1hc','tower-task32-v4-e2hc',
       'tower-task32-gateway','tower-task32-tunnel','tower-minimal-tunnel']
services={u:subprocess.check_output(['systemctl','show',u,'-p','ActiveState','-p','MainPID',
    '-p','ExecMainStartTimestamp'],text=True).strip() for u in units}
old=read('summary.json')['services_at_completion']
metrics={k:{v:max(c['metrics'][k][v] for c in bf['cases']) for v in ['max_abs','rmse','joint_max_abs_rad','gripper_max_abs_m']}
    for k in ['step1','step10']}
report={'utc':now(),'rlinf_pin':PIN,'source_and_converted_weights_unchanged':True,'original_artifacts_unchanged':original_artifacts,
    'source_service_files_unchanged':True,'vendor_unchanged':True,'bf16_passed':bf['passed'],'bf16_cases':4,'bf16_worst_case':metrics,
    'bf16_case_passed':[c['passed'] for c in bf['cases']],'websocket_passed':ws['passed'],'websocket_server_closed':ws['server_closed'],
    'fp32_verified_core_unchanged':True,'services_at_completion':services,'services_same_pid_start_as_phase1':services==old,
    'gpu_used':False,'v007_simulation_executed':False,'rl_training_executed':False,'full_rlinf_runtime_executed':False,
    'official_endpoints_probed':False,'production_release_ready':False,
    'next_gate':'Resolve BF16 discrepancies and run target-backend checks before equivalent-policy closed-loop acceptance',
    'limitations':['Synthetic WebSocket tests are not simulator rollout or policy success scores',
        'Shared-prefix diagnosis injects reference activations and cannot establish end-to-end equivalence',
        'Four train-only observations are not a full input-distribution proof',
        'CPU results do not certify GPU numerics, throughput or RL gradients']}
write_report('v2/summary.json',report)
files=[p for p in HERE.glob('*.py') if str(p.relative_to(HERE)) not in initial['files']]
files+=list((HERE/'reports/v2').glob('*.json'))
manifest={'utc':now(),'first_manifest_sha256':sha(HERE/'reports/artifact_manifest.json'),
    'model_sha256':conversion['model_sha256'],'production_release_ready':False,
    'files':{str(p.relative_to(HERE)):sha(p) for p in sorted(files) if p.name!='artifact_manifest.json'}}
write_report('v2/artifact_manifest.json',manifest)
print(json.dumps({'bf16_passed':bf['passed'],'worst_case':metrics,'websocket_passed':ws['passed'],
    'original_artifacts_unchanged':len(original_artifacts),'services_unchanged':services==old}),flush=True)
