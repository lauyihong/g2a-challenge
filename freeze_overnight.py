"""Freeze every planned run and validation-selected representatives before regression tests."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/nvme4/tower-challenge-training/comparison');D=R/'overnight'
GROUPS={'act_frozen':['act_s42','act_s43','act_s44','act_s45'],'act_visual':['act_e2e_s42','act_e2e_s43'],
 'dp':['dp_minmax_s42','dp_minmax_s43'],'pi05':['pi05_lora_s42_extended','pi05_lora_s43_extended']}
NEW=['act_s44','act_s45','dp_minmax_s43','act_e2e_s42','act_e2e_s43','pi05_lora_s43_extended']
def file_hash(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 assert (D/'torch_complete.json').exists() and (D/'pi_complete.json').exists()
 destination=D/'FROZEN_CANDIDATES.json';assert not destination.exists()
 records={};chosen={}
 for group,names in GROUPS.items():
  for name in names:
   p=R/'runs'/name;pi=name.startswith('pi05');val=p/('eval_validation_zero0.json' if pi else 'final_validation.json')
   conf=json.loads((p/'config.json').read_text());complete=json.loads((p/'complete.json').read_text());best=json.loads((p/'best_metrics.json').read_text())
   assert complete['steps']>=conf['steps'],f'Incomplete planned run {name}'
   ck=p/'checkpoints'/str(best['step'])/'params' if pi else p/'best.pt'
   files=sorted(x for x in ck.rglob('*') if x.is_file()) if pi else [ck]
   records[name]={'group':group,'config_sha256':file_hash(p/'config.json'),'checkpoint_step':best['step'],'checkpoint':str(ck),
    'checkpoint_files':{str(x.relative_to(p)):file_hash(x) for x in files},'validation':json.loads(val.read_text()),
    'complete':complete,'is_new_run':name in NEW}
  chosen[group]=min(names,key=lambda name:records[name]['validation']['aggregate']['normalized_active_mse'])
 out={'frozen_utc':datetime.now(timezone.utc).isoformat(),'groups':GROUPS,'records':records,'representatives':chosen,'new_runs':NEW,
  'selection':'lowest dense-validation normalized_active_mse per route; seed results all retained',
  'test_status':'Original test already exposed in round1; new results are regression checks, not fresh independent blind tests',
  'protocol_sha256':file_hash(R/'data_protocol.json')}
 destination.write_text(json.dumps(out,indent=2));print(json.dumps({'representatives':chosen,'frozen_utc':out['frozen_utc']}),flush=True)
if __name__=='__main__':main()
