"""Where is the gripper relative to the block when it closes: demonstrations vs the 'both' diagnostic rollout.

CPU only, offline. Forward kinematics uses the unmodified proxy model. Demonstration block poses are
read for analysis only; nothing here is a policy evaluation.
"""
import os
os.environ.setdefault('MUJOCO_GL','osmesa')
import sys,json,pathlib
import numpy as np,h5py
B=pathlib.Path('/nvme4/tower-challenge-training');C=B/'comparison';E=B/'evaluation';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(E/'simulation'));from env import Env
split=json.loads((C/'data_protocol.json').read_text())['split'];f=lambda x:np.asarray(x,dtype=float).round(2).tolist()
demo=json.loads((P/'step2_boundary_stats.json').read_text())['demonstrations_train']['command_minus_state_mean'];OFF=np.array([demo[f'back_j{i}'] for i in range(1,8)])
e=Env(render=False)
def fk(q,blocks):
 e.reset(np.asarray(q,dtype=float),np.asarray(blocks,dtype=float));return (e.d.body('back_gripper_link1').xpos+e.d.body('back_gripper_link2').xpos)/2
def rot(quat_xyzw):
 x,y,z,w=quat_xyzw;return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def relative(g,block):return rot(block[3:]).T@(g-block[:3])*1000  # mm, block frame
def demo_close(ep):
 s=np.load(C/'prepared'/ep/'state.npy')[:,:16];idx=np.load(C/'prepared'/ep/'source_indices.npy')
 with h5py.File(next((B/'data/data/task3-2_vertical_stacking_2').glob(ep+'.hdf5'))) as h:blocks=h['sim/block_poses'][:]
 t=int(np.argmax(s[:,15]<.06));b=blocks[idx[t]];g=fk(s[t],b);k=6+int(np.argmin(np.linalg.norm(b[6:,:3]-g,axis=1)))
 return dict(episode=ep,close_time_s=t/10,block=k,block_is_upper=bool(b[k,2]>=b[6:,2].max()-1e-6),gripper_minus_block_world_mm=f((g-b[k,:3])*1000),gripper_in_block_frame_mm=f(relative(g,b[k])),block_moved_before_close_mm=float(np.linalg.norm(b[k,:3]-blocks[0][k,:3])*1000),state=s[t].tolist())
train=[demo_close(ep) for ep in split['train']];ref=demo_close('episode_000046_20260910T083509Z_16b9d0ad')
W=np.array([r['gripper_minus_block_world_mm'] for r in train]);L=np.array([r['gripper_in_block_frame_mm'] for r in train])
out=dict(scope='offline diagnostic; gripper reference = midpoint of the two back finger bodies, not fingertip clearance; mm',
 train_demonstrations=dict(episodes=len(train),first_block_is_upper_fraction=float(np.mean([r['block_is_upper'] for r in train])),close_time_s_median=float(np.median([r['close_time_s'] for r in train])),
  world_mean=f(W.mean(0)),world_std=f(W.std(0)),block_frame_mean=f(L.mean(0)),block_frame_std=f(L.std(0)),distance_mean_std=f([np.linalg.norm(W,axis=1).mean(),np.linalg.norm(W,axis=1).std()])),
 demonstration_same_scene_46={k:v for k,v in ref.items() if k!='state'})
rolls={}
for tag in ['both','left_center','back_offset','none']:
 tr=np.load(P/'closed_loop'/tag/'trajectory.npz');s=tr['state'];b=tr['block_poses'];t=int(np.argmax(s[:,15]<.06));b0=b[0];g=fk(s[t],b0);k=6+int(np.argmin(np.linalg.norm(b0[6:,:3]-g,axis=1)))
 believed=s[t].astype(float).copy();believed[8:15]-=OFF;gb=fk(believed,b0)
 # Same initial layout as demonstration 46, so the demonstration grasp pose is a direct reference.
 rolls[tag]=dict(close_time_s=t/10,nearest_block=k,block_is_upper=bool(b0[k,2]>=b0[6:,2].max()-1e-6),block_displaced_at_close_mm=float(np.linalg.norm(b[t,k,:3]-b0[k,:3])*1000),
  actual_gripper_in_initial_block_frame_mm=f(relative(g,b0[k])),actual_gripper_minus_block_world_mm=f((g-b0[k,:3])*1000),
  believed_gripper_in_initial_block_frame_mm=f(relative(gb,b0[k])),believed_gripper_minus_block_world_mm=f((gb-b0[k,:3])*1000),
  actual_minus_believed_world_mm=f((g-gb)*1000),actual_minus_demo46_world_mm=f((g-b0[k,:3])*1000-np.array(ref['gripper_minus_block_world_mm'])),believed_minus_demo46_world_mm=f((gb-b0[k,:3])*1000-np.array(ref['gripper_minus_block_world_mm'])),
  back_joint_state_minus_demo46_close_state_rad=np.round(s[t,8:15]-np.array(ref['state'])[8:15],4).tolist())
out['rollouts']=rolls;out['note']='believed = forward kinematics of the state after the diagnostic preprocessing (back arm minus train mean command-state offset); for none/left_center it is the hypothetical demonstration-like pose for the same commands'
e.close();(P/'grasp_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=1))
