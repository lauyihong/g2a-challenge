"""Export the validation-selected ACT candidate, preserving round-one artifacts."""
import hashlib,json
from pathlib import Path
import torch
R=Path('/nvme4/tower-challenge-training/comparison');D=R/'overnight';O=D/'report';O.mkdir(exist_ok=True)
frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text())
names=[frozen['representatives'][k] for k in ['act_frozen','act_visual']]
name=min(names,key=lambda n:frozen['records'][n]['validation']['aggregate']['normalized_active_mse'])
source=R/'runs'/name/'best.pt';target=O/'act_candidate.pt';assert not target.exists()
ck=torch.load(source,map_location='cpu',weights_only=False)
torch.save({k:ck[k] for k in ['model','norms','config','step']},target)
loaded=torch.load(target,map_location='cpu',weights_only=False)
assert all(torch.equal(v,loaded['model'][k]) for k,v in ck['model'].items())
manifest={'run':name,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'export':str(target),
 'export_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'export_bytes':target.stat().st_size,'selected_step':ck['step'],
 'selection':'best dense-validation normalized_active_mse among predeclared ACT configurations; does not use regression test or perturbation scores',
 'scope':'offline deployable ACT candidate; review robustness report before any future closed-loop deployment',
 'train_vision':ck['config'].get('train_vision',False)}
(O/'act_candidate_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest))
