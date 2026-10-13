"""Whitelist-only local reproducibility bundle. Never includes credentials or raw images."""
import hashlib,json,tarfile
from pathlib import Path
R=Path('/nvme4/tower-challenge-training');C=R/'comparison';D=C/'overnight';O=D/'report'
frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text());files={}
for name in ['comparison_models.py','comparison_run.py','comparison_metrics.py','comparison_pi05.py','comparison_evaluate.py','comparison_policy.py','check_comparison_interface.py',
 'check_overnight.py','run_overnight.py','overnight_robustness.py','freeze_overnight.py','run_overnight_evaluation.py','report_overnight.py','export_overnight_candidate.py','package_overnight.py','finish_overnight.py',
 'watch_pi_tensorboard.py','comparison_data.py','comparison_features.py','prepare_first_batch.py','bootstrap_comparison.py','download_pi05.py','check_robust_inputs.py','select_overnight_deployment.py','audit_overnight.py']:
 p=R/name
 if p.exists():files['code/'+name]=p
for name in ['OVERNIGHT_PLAN.md','OVERNIGHT_STATUS.md','OVERNIGHT_RESULTS.md','OVERNIGHT_REPRODUCE.md','PROJECT_LOG.md','REPRODUCE_EXPERIMENTS.md']:
 p=R/name
 if p.exists():files['docs/'+name]=p
for name in ['data_protocol.json','data_protocol.sha256','norms.npz','sources.json','requirements-torch.txt','requirements-pi05.txt']:
 files[name]=C/name
for name in ['FROZEN_CANDIDATES.json','preflight.json','robust_inputs_check.json','frozen_act_interface_check.json','torch_complete.json','pi_complete.json','evaluation_complete.json']:
 files['overnight/'+name]=D/name
for p in (C/'interface').glob('*.py'):files['interface/'+p.name]=p
for name in [n for group in frozen['groups'].values() for n in group]+['pi05_lora_s43']:
 for p in (C/'runs'/name).iterdir():
  if p.is_file() and p.suffix in ['.json','.jsonl','.npz']:files['runs/'+name+'/'+p.name]=p
for p in O.iterdir():
 if p.is_file() and p.suffix in ['.json','.csv','.png'] and p.name!='bundle_manifest.json':files['report/'+p.name]=p
for p in (D/'robustness').rglob('*'):
 if p.is_file() and p.suffix in ['.json','.npz']:files['robustness/'+str(p.relative_to(D/'robustness'))]=p
for version in ['final','overnight']:
 for p in (C/'code_snapshot'/version).rglob('*'):
  if p.is_file():files['code_snapshot/'+version+'/'+str(p.relative_to(C/'code_snapshot'/version))]=p
target=O/'reproducibility_bundle.tar.gz'
with tarfile.open(target,'w:gz') as t:
 for arc,p in sorted(files.items()):t.add(p,arcname=arc,recursive=False)
manifest={'file':target.name,'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
 'files':{arc:hashlib.sha256(p.read_bytes()).hexdigest() for arc,p in sorted(files.items())},
 'note':'No raw images, private credentials, pretrained bases or full training checkpoints; candidate weights exported separately. Both stored only on user-owned server/local workspace.'}
(O/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k!='files'}))
