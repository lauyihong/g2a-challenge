"""Record all final candidate selections before looking at any model's test results."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/nvme4/tower-challenge-training/comparison')
names=['state_long_s42','act_s42','act_s43','act_stateonly_s42','dp_minmax_s42','pi05_lora_s42_extended']
out={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':(R/'data_protocol.sha256').read_text(),
 'selection':'lowest validation normalized_active_mse; ACT candidate seed43 chosen on validation; no further training/tuning after this freeze',
 'test_windows_per_episode':64,'test_episodes':8,'candidates':{}}
for name in names:
 p=R/'runs'/name
 assert (p/'complete.json').exists(),f'Training incomplete: {name}'
 assert not (p/'final_test.json').exists() and not (p/'eval_test_zero0.json').exists()
 best=json.loads((p/'best_metrics.json').read_text());conf=json.loads((p/'config.json').read_text())
 record={'selected_step':best['step'],'validation_selection_score':best['normalized_active_mse'],'config_sha256':hashlib.sha256((p/'config.json').read_bytes()).hexdigest()}
 if (p/'best.pt').exists():record['checkpoint_sha256']=hashlib.sha256((p/'best.pt').read_bytes()).hexdigest()
 else:
  folder=p/'checkpoints'/str(best['step'])
  assert folder.is_dir();record['checkpoint_directory']=str(folder)
 out['candidates'][name]=record
dest=R/'FINAL_CANDIDATES.json'
assert not dest.exists(), 'Candidate selection already frozen'
dest.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
