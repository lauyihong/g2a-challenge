"""Record an evidence-based deployment recommendation without changing any trained weights."""
import hashlib,json,shutil
from pathlib import Path
R=Path('/nvme4/tower-challenge-training/comparison');D=R/'overnight';O=D/'report'
report=json.loads((O/'results.json').read_text());frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text())
assert frozen['representatives']['act_frozen']=='act_s43'
source=R/'report/act_candidate.pt';target=O/'act_frozen_candidate.pt'
original=json.loads((R/'report/act_candidate_manifest.json').read_text())
check=json.loads((D/'frozen_act_interface_check.json').read_text())
sha=hashlib.sha256(source.read_bytes()).hexdigest()
assert sha==original['export_sha256']==check['checkpoint_sha256'] and check['status']=='passed'
if not target.exists():shutil.copyfile(source,target)
assert hashlib.sha256(target.read_bytes()).hexdigest()==sha
shutil.copyfile(D/'frozen_act_interface_check.json',O/'frozen_act_interface_check.json')
decision={'primary':{'run':'act_s43','file':str(target),'sha256':sha,'bytes':target.stat().st_size,'interface_report':'frozen_act_interface_check.json'},
 'clean_validation_best_act':json.loads((O/'act_candidate_manifest.json').read_text()),
 'pi05_backup':{'run':frozen['representatives']['pi05'],'checkpoint':frozen['records'][frozen['representatives']['pi05']]['checkpoint'],'interface_status':'native offline sampling evaluated; no WebSocket adapter built'},
 'basis':'Frozen ACT is the low-cost primary route. Its four seeds reproduce low validation error and ~6 ms inference. Fine-tuning vision produces small joint-error improvements with paired episode confidence intervals crossing zero, mixed gripper changes, and much worse external-black sensitivity. Pi0.5 remains a higher-cost backup with stronger brightness/external-black sensitivity results.',
 'selection_scope':'Weights selected within each route using validation only before regression. Deployment route recommendation additionally uses validation perturbation diagnostics and resource costs; regression test is corroborative, not a selection criterion.',
 'constraints':'Offline candidate only; no public deployment or official submission. External-black stress is artificial and does not establish real deployment failure rates.'}
(O/'deployment_recommendation.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2))
