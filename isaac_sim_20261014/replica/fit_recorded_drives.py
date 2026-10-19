"""Offline drive identification on training split only, using recorded efforts."""
import pathlib,json,numpy as np,h5py
from scipy.optimize import lsq_linear
W=pathlib.Path('/root/autodl-tmp/tower_sim')
p=json.loads((W/'reference/protocol/data_protocol.json').read_text())
print('PROTOCOL_KEYS',p.keys(),flush=True)
print('SPLIT_STRUCTURE',{k:str(v)[:300] for k,v in p.items() if k!='audit'},flush=True)
files=[next((W/'data/task3-2_vertical_stacking_2').glob('episode_'+i+'*')) for i in ['000001','000002','000003','000008','000041']]
rows=[]
for fpath in files:
 with h5py.File(fpath,'r') as f:
  assert fpath.stem in p['split']['train']
  rows.append([np.asarray(f[k],dtype=float) for k in ['leader/qpos','observations/qpos','sim/joint_velocities','sim/joint_efforts']])
result={'episodes':[f.stem for f in files],'candidates':[]}
for lag in [0,1,2]:
 params=[]
 for j in range(16):
  if j in [7,15]:continue
  X=[];y=[]
  for cmd,q,v,tau in rows:
   sl=slice(3,-3);c=cmd[3-lag:len(q)-3-lag,j]
   X.append(np.c_[c-q[sl,j],-v[sl,j]]);y.append(tau[sl,j])
  X=np.concatenate(X);y=np.concatenate(y);fit=lsq_linear(X,y,bounds=([0,0],[20000,1000]))
  params.append({'joint_index':j,'kp':float(fit.x[0]),'kd':float(fit.x[1]),'rmse':float(np.sqrt(np.mean((X@fit.x-y)**2)))})
 result['candidates'].append({'lag':lag,'parameters':params})
(W/'replica/results/recorded_drive_fit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
