"""Step 5: measure how the frozen proxy responds to recorded demonstration commands.

CPU only. Measurement, not calibration: no environment parameter is changed and nothing here is a
policy result. Five train-split episodes are replayed at the 10 Hz command rate used in closed loop.
"""
import os
os.environ.setdefault('MUJOCO_GL','osmesa')
import sys,json,hashlib,pathlib
import numpy as np,h5py
B=pathlib.Path('/nvme4/tower-challenge-training');C=B/'comparison';E=B/'evaluation';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(E/'simulation'));from env import Env
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
ENV_FILES=json.loads((E/'policy_only_20261012/PROTOCOL.json').read_text())['environment_files']
for x in ENV_FILES:assert sha(x['path'])==x['sha256'],x['path']
J=slice(8,15);f=lambda x:np.asarray(x,dtype=float).round(6).tolist();rows=[]
for ep in json.loads((C/'data_protocol.json').read_text())['split']['train'][:5]:
 s=np.load(C/'prepared'/ep/'state.npy')[:,:16];a=np.load(C/'prepared'/ep/'actions.npy')[:,:16];n=min(len(s),len(a))-1
 with h5py.File(next((B/'data/data/task3-2_vertical_stacking_2').glob(ep+'.hdf5'))) as h:q0=h['observations/qpos'][0];blocks=h['sim/block_poses'][0]
 e=Env(render=False);e.reset(q0,blocks);sim=[e.state().copy()]
 for t in range(n):sim.append(e.step(a[t],.1).copy())
 e.close();sim=np.array(sim)
 # Free replay from the initial frame, both compared one step after each command.
 rec=a[:n]-s[1:n+1];prox=a[:n]-sim[1:n+1];div=sim[:n+1]-s[:n+1]
 rows.append(dict(episode=ep,steps=n,recorded_command_minus_next_state_mean=f(rec[:,J].mean(0)),proxy_command_minus_next_state_mean=f(prox[:,J].mean(0)),recorded_absmean=f(np.abs(rec[:,J]).mean(0)),proxy_absmean=f(np.abs(prox[:,J]).mean(0)),
  proxy_minus_recorded_state_mean=f(div[:,J].mean(0)),proxy_minus_recorded_state_at_1s_5s_end=f(div[[10,50,n]][:,J]),left_arm_proxy_minus_recorded_state_mean=f(div[:,:7].mean(0)),left_arm_recorded_command_minus_state_mean=f((a[:n,:7]-s[:n,:7]).mean(0))))
 print('EPISODE',json.dumps(rows[-1]),flush=True)
for x in ENV_FILES:assert sha(x['path'])==x['sha256'],x['path']
agg=lambda k:f(np.mean([r[k] for r in rows],axis=0))
out=dict(scope='proxy response to recorded 10Hz commands, train split, free replay from frame 0; measurement only, environment unchanged; block interaction outcomes ignored',joints='back arm j1..j7, rad',
 mean_recorded_command_minus_next_state=agg('recorded_command_minus_next_state_mean'),mean_proxy_command_minus_next_state=agg('proxy_command_minus_next_state_mean'),mean_proxy_minus_recorded_state=agg('proxy_minus_recorded_state_mean'),
 left_arm_mean_proxy_minus_recorded_state=agg('left_arm_proxy_minus_recorded_state_mean'),episodes=rows,environment_files_unchanged=True)
(P/'step5_control_response.json').write_text(json.dumps(out,indent=2));print('SUMMARY',json.dumps({k:v for k,v in out.items() if k!='episodes'}),flush=True)
