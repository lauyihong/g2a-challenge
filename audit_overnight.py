"""Final CPU audit of the declared experiment matrix, numerical results and actual weight files."""
import hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from comparison_metrics import metrics
R=Path('/nvme4/tower-challenge-training/comparison');D=R/'overnight';O=D/'report'
frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text());report=json.loads((O/'results.json').read_text());norm=dict(np.load(R/'norms.npz'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()
assert frozen['protocol_sha256']==sha(R/'data_protocol.json')
checked=[];weight_files=0
for name,record in frozen['records'].items():
 p=R/'runs'/name;conf=json.loads((p/'config.json').read_text());complete=json.loads((p/'complete.json').read_text())
 assert complete['steps']==conf['steps'] and sha(p/'config.json')==record['config_sha256']
 for path,digest in record['checkpoint_files'].items():
  assert sha(p/path)==digest, str(p/path);weight_files+=1
 for split in ['validation','test']:
  pi=name.startswith('pi05');file=p/(f'predictions_{split}_zero0.npz' if pi else f'final_{split}_predictions.npz')
  z=np.load(file);assert np.isfinite(z['pred']).all() and z['pred'].shape==((448 if split=='validation' else 512),16,18)
  recomputed=metrics(z['pred'],z['target'],z['state'],norm)
  stored=report['details'][name][split]['aggregate']
  assert all(np.isclose(value,stored[key],rtol=1e-5,atol=1e-8) for key,value in recomputed.items())
  checked.append({'run':name,'split':split,'numeric_metrics_recomputed':True})
robust_count=0
for group,name in frozen['representatives'].items():
 data=report['robustness'][group];assert len(data['conditions'])==5
 for condition,entry in data['conditions'].items():
  z=np.load(D/'robustness'/name/(condition+'.npz'));assert z['pred'].shape==(112,16,18) and np.isfinite(z['pred']).all()
  actual=metrics(z['pred'],z['target'],z['state'],norm)
  assert all(np.isclose(value,entry['aggregate'][key],rtol=1e-5,atol=1e-8) for key,value in actual.items());robust_count+=1
deployment=json.loads((O/'deployment_recommendation.json').read_text())
primary=deployment['primary'];assert sha(Path(primary['file']))==primary['sha256']
visual=deployment['clean_validation_best_act'];assert sha(Path(visual['export']))==visual['export_sha256']
for report_name,path,digest in [('frozen_act_interface_check.json',primary['file'],primary['sha256']),('interface_check.json',visual['export'],visual['export_sha256'])]:
 c=json.loads((O/report_name).read_text());assert c['status']=='passed' and c['checkpoint_sha256']==digest and c['action_shape']==[16,18]
services={}
for unit in ['tower-overnight-torch','tower-overnight-pi','tower-overnight-evaluation','tower-overnight-finish']:
 raw=subprocess.check_output(['systemctl','show',unit,'-p','ActiveState','-p','Result','-p','ExecMainStatus'],text=True)
 item=dict(x.split('=',1) for x in raw.splitlines() if '=' in x)
 assert item['ActiveState']=='inactive' and item['Result']=='success' and item['ExecMainStatus']=='0';services[unit]=item
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).strip();assert not gpu
for unit in ['tower-minimal-policy','tower-minimal-tunnel','tower-tensorboard']:
 assert subprocess.check_output(['systemctl','is-active',unit],text=True).strip()=='active'
out={'status':'passed','at_utc':datetime.now(timezone.utc).isoformat(),'matrix_counts':{k:len(v) for k,v in frozen['groups'].items()},
 'checkpoint_files_rehashed':weight_files,'metric_recomputations':checked,'perturbation_metric_recomputations':robust_count,
 'both_export_and_interface_hashes_match':True,'training_and_evaluation_services':services,'gpu_compute_processes':[],
 'original_hold_tunnel_tensorboard_active':True,'scope':'All computation, model and numerical gates; final local archive/document hashes and heartbeat shutdown audited separately'}
(O/'completion_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
