"""Expert positive controls in the frozen proxy: can recorded demonstrations complete the task at all?

CPU only. NOT a policy evaluation: these replays read whole demonstrations by design, to measure
which action-label definition is executable in the unmodified environment. Same 10 Hz stepping,
grasp rule and success rule as the closed-loop rollouts.
"""
import os
os.environ.setdefault('MUJOCO_GL','osmesa')
import sys,json,hashlib,pathlib
import numpy as np,h5py
B=pathlib.Path('/nvme4/tower-challenge-training');C=B/'comparison';E=B/'evaluation';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(E/'simulation'));from env import Env
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
ENV_FILES=json.loads((E/'policy_only_20261012/PROTOCOL.json').read_text())['environment_files']
def check():
 for x in ENV_FILES:assert sha(x['path'])==x['sha256'],x['path']
check();split=json.loads((C/'data_protocol.json').read_text())['split']
d=json.loads((P/'step2_boundary_stats.json').read_text())['demonstrations_train']['command_minus_state_mean']
OFF=np.zeros(16);OFF[:7]=[d[f'left_j{i}'] for i in range(1,8)];OFF[8:15]=[d[f'back_j{i}'] for i in range(1,8)]  # train mean command-state, joints only
def targets(kind,s,a):
 n=len(a)-1
 if kind=='recorded_command':return a[:n]
 if kind=='command_minus_mean_offset':return a[:n]-OFF
 if kind=='next_state_with_recorded_gripper_command':
  t=s[1:n+1].copy();t[:,[7,15]]=a[:n][:,[7,15]];return t
 raise ValueError(kind)
def replay(ep,kind):
 s=np.load(C/'prepared'/ep/'state.npy')[:,:16].astype(float);a=np.load(C/'prepared'/ep/'actions.npy')[:,:16].astype(float)
 with h5py.File(next((B/'data/data/task3-2_vertical_stacking_2').glob(ep+'.hdf5'))) as h:q0=h['observations/qpos'][0];blocks=h['sim/block_poses'][0]
 e=Env(render=False);e.reset(q0,blocks);b0=e.blocks().copy();held=np.zeros(2,int);held_max=np.zeros(2,int);stable=0;success=False;first_grasp=None;placed_max=0;maxlift=np.zeros(2);err=[]
 tg=targets(kind,s,a);tail=np.repeat(tg[-1:],30,axis=0)  # hold the final target 3 s so the stability rule can be met
 for i,x in enumerate(np.concatenate([tg,tail])):
  q=e.step(x,.1);st=e.status();lift=e.blocks()[6:,2]-b0[6:,2];maxlift=np.maximum(maxlift,lift)
  if i<len(tg)-1:err.append(q[8:15]-s[i+1,8:15])
  bilateral=np.array([{'back_gripper_link1','back_gripper_link2'}<=set(c) for c in st['finger_contacts']]);h=bilateral&(lift>.02);held=np.where(h,held+1,0);held_max=np.maximum(held_max,held)
  if (held>=5).any() and first_grasp is None:first_grasp=(i+1)/10
  placed_max=max(placed_max,st['placed_near_target']);stable=stable+1 if st['success_candidate'] and not any(st['finger_contacts']) else 0;success=success or stable>=10
 final=e.status();e.close();err=np.array(err)
 return dict(episode=ep,kind=kind,task_success=bool(success),grasp_pass=bool((held_max>=5).any()),first_valid_grasp_s=first_grasp,max_held_lift_s=(held_max/10).tolist(),max_lift_mm=(maxlift*1000).round(1).tolist(),placed_near_target_final=final['placed_near_target'],placed_near_target_max=placed_max,fallen=final['fallen'],back_state_minus_recorded_state_rmse_rad=float(np.sqrt((err**2).mean())),back_j4_state_minus_recorded_mean_rad=float(err[:,3].mean()))
KINDS=['recorded_command','command_minus_mean_offset','next_state_with_recorded_gripper_command']
episodes=['episode_000046_20260910T083509Z_16b9d0ad']+split['train'][:5]+split['validation'][:3];episodes=list(dict.fromkeys(episodes));rows=[]
for ep in episodes:
 for k in KINDS:
  rows.append(replay(ep,k));print('REPLAY',json.dumps(rows[-1]),flush=True)
check()
summary={k:dict(episodes=len(episodes),task_success=sum(r['task_success'] for r in rows if r['kind']==k),grasp_pass=sum(r['grasp_pass'] for r in rows if r['kind']==k),mean_state_rmse_rad=float(np.mean([r['back_state_minus_recorded_state_rmse_rad'] for r in rows if r['kind']==k]))) for k in KINDS}
(P/'expert_replay.json').write_text(json.dumps(dict(scope='expert replay positive controls in the unmodified proxy; reads full demonstrations; NOT a policy evaluation and not a success rate of any policy',definitions=dict(recorded_command='leader commands as recorded (the labels pi05 was trained on)',command_minus_mean_offset='recorded commands minus the fixed train-mean (command-state) per joint',next_state_with_recorded_gripper_command='joint targets = recorded next follower state; gripper targets = recorded gripper commands'),summary=summary,episodes=rows,environment_files_unchanged=True),indent=2))
print('SUMMARY',json.dumps(summary),flush=True)
