import json
from pathlib import Path
import numpy as np
R=Path('/nvme4/tower-challenge-training/comparison')
out={}
for name in ['state_long_s42','act_s42','act_s43','act_stateonly_s42','dp_minmax_s42','pi05_lora_s42','pi05_lora_s42_extended']:
 for split in ['validation','test']:
  p=R/'runs'/name/f'final_{split}.json'
  if not p.exists():p=R/'runs'/name/f'eval_{split}_zero0.json'
  if not p.exists():continue
  data=json.loads(p.read_text());episode=[x['active_joint_rmse_rad'] for x in data['per_episode'].values()]
  # Confidence bounds resample episodes, never overlapping windows as independent observations.
  rng=np.random.default_rng(20261011);boot=np.mean(rng.choice(episode,(10000,len(episode)),replace=True),axis=1)
  out[name+'_'+split]={'joint_rmse_episode_mean':float(np.mean(episode)),'joint_rmse_episode_min':float(np.min(episode)),
   'joint_rmse_episode_max':float(np.max(episode)),'episode_mean_bootstrap_95pct':np.quantile(boot,[.025,.975]).tolist(),
   'worst_start_phases':sorted(data.get('by_start_phase',{}).items(),key=lambda x:x[1]['active_joint_rmse_rad'],reverse=True)[:3]}
(R/'report/episode_diagnostics.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
