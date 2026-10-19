"""Identify PhysX PD gains from a training recording, never from learned-policy scores.
Finite-difference Gauss-Newton on first 9 seconds (before first object contact).
"""
import json,pathlib,time
from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'renderer':'RealTimePathTracing'})
import numpy as np,h5py
from replica_env import Replica,W
cfg=json.loads((W/'replica/configs/v003_static_ratio.json').read_text())
e=Replica(app,cfg)
ep='episode_000001_20260910T023237Z_306148c8'
protocol=json.loads((W/'reference/protocol/data_protocol.json').read_text());assert ep in protocol['split']['train']
with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob(ep+'*')),'r') as f:
 qref=f['observations/qpos'][:271].astype(float);cmd=f['leader/qpos'][:271];blocks=f['sim/block_poses'][0]
scene={'qpos':qref[0].tolist(),'block_poses':blocks.tolist()}
out=W/'replica/results/fit_trajectory_v004';out.mkdir(exist_ok=False)
x=np.log(np.r_[cfg['kp'][1],cfg['kd'][1]]);history=[];count=0
def run(x):
 global count
 kp,kd=e.arms[1].get_gains()
 for j in range(7):kp[0,e.ids[1][f'joint{j+1}']]=np.exp(x[j]);kd[0,e.ids[1][f'joint{j+1}']]=np.exp(x[7+j])
 e.arms[1].set_gains(kp,kd);e.reset(scene)
 qs=[e.state()]
 for a in cmd[:-1]:qs.append(e.step(a))
 q=np.asarray(qs);r=(q[1:,8:15]-qref[1:,8:15]).ravel();loss=float(np.mean(r*r));count+=1
 history.append({'evaluation':count,'kp':np.exp(x[:7]).tolist(),'kd':np.exp(x[7:]).tolist(),'rmse':float(np.sqrt(loss))})
 (out/'history.json').write_text(json.dumps(history,indent=2));print('FIT_EVAL',count,np.sqrt(loss),flush=True)
 return r
r=run(x)
for iteration in range(6):
 eps=.08;cols=[]
 for j in range(14):
  xx=x.copy();xx[j]+=eps;cols.append((run(xx)-r)/eps)
 J=np.stack(cols,axis=1);delta=np.linalg.solve(J.T@J+np.eye(14)*1e-5,-J.T@r);delta=np.clip(delta,-.7,.7)
 accepted=False
 for scale in [1,.5,.25]:
  xx=np.clip(x+delta*scale,np.log(.01),np.log(50000));rr=run(xx)
  if np.mean(rr*rr)<np.mean(r*r):x=xx;r=rr;accepted=True;break
 cfg['version']='v004_train_trajectory';cfg['kp'][1]=np.exp(x[:7]).tolist();cfg['kd'][1]=np.exp(x[7:]).tolist();cfg['provenance']={'method':'PhysX finite-difference Gauss-Newton against training observed qpos; first 9 seconds, before object contact','episode':ep,'iterations':iteration+1,'train_back_rmse_rad':float(np.sqrt(np.mean(r*r)))}
 (out/f'iteration_{iteration+1}.json').write_text(json.dumps(cfg,indent=2));(W/'replica/configs/v004_train_trajectory.json').write_text(json.dumps(cfg,indent=2))
 print('FIT_ITERATION',iteration+1,'accepted',accepted,'rmse',np.sqrt(np.mean(r*r)),flush=True)
 if not accepted:break
app.close()
