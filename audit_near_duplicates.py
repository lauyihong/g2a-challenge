"""Cross-split near-duplicate audit. Does not alter the frozen split or model inputs."""
import json
from pathlib import Path
import numpy as np
R=Path('/nvme4/tower-challenge-training/comparison');p=json.loads((R/'data_protocol.json').read_text())
samples={};splits={};layouts={}
for s,es in p['split'].items():
 for e in es:
  a=np.load(R/'prepared'/e/'actions.npy');x=np.linspace(0,1,len(a));target=np.linspace(0,1,256)
  samples[e]=np.stack([np.interp(target,x,a[:,j]) for j in range(8,16)],1);splits[e]=s
for a in p['audit']:layouts[a['episode']]=np.asarray(a['initial_layout_rounded_mm'])
cross=[];ids=list(samples)
for i,e in enumerate(ids):
 for f in ids[i+1:]:
  if splits[e]==splits[f]:continue
  delta=samples[e]-samples[f]
  cross.append({'episodes':[e,f],'splits':[splits[e],splits[f]],'aligned_active_joint_rmse_rad':float(np.sqrt(np.mean(delta[:,:7]**2))),
   'aligned_gripper_mae':float(np.mean(abs(delta[:,7]))),
   'max_initial_position_difference_m_rounded':float(np.max(abs(layouts[e][...,:3]-layouts[f][...,:3])))})
cross.sort(key=lambda x:x['aligned_active_joint_rmse_rad'])
flags=[x for x in cross if x['aligned_active_joint_rmse_rad']<.001 and x['aligned_gripper_mae']<.0001]
out={'comparison':'256 uniform normalized-episode-time points; active back arm and gripper only',
 'screening_thresholds':{'joint_rmse_rad':.001,'gripper_mae':.0001},'cross_split_pairs':len(cross),
 'near_duplicate_flags':flags,'nearest_cross_split_pairs':cross[:10],
 'interpretation':'Diagnostic threshold only. Distinct episodes may remain highly correlated due to common task and scripted demonstration distribution.'}
(R/'near_duplicate_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
