import hashlib,json
from pathlib import Path
import torch
R=Path('/nvme4/tower-challenge-training/comparison')
source=R/'runs/act_s43/best.pt';target=R/'report/act_candidate.pt'
ck=torch.load(source,map_location='cpu',weights_only=False)
torch.save({k:ck[k] for k in ['model','norms','config','step']},target)
loaded=torch.load(target,map_location='cpu',weights_only=False)
assert all(torch.equal(v,loaded['model'][k]) for k,v in ck['model'].items())
report={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'export':str(target),
 'export_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'export_bytes':target.stat().st_size,'selected_step':ck['step'],
 'selection_basis':'lowest validation normalized_active_mse among ACT seeds42/43; before test results',
 'note':'Inference export omits optimizer; original checkpoint retained on server'}
(R/'report/act_candidate_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
