"""Expert diagnostics only. Commands drive joints; block transforms set only at reset."""
import argparse,json,pathlib,time,hashlib,os
ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/v001_profile.json');ap.add_argument('--episodes',default='000046');ap.add_argument('--tag',required=True);ap.add_argument('--source',default='leader/qpos');ap.add_argument('--seconds',type=float,default=1e9);ap.add_argument('--gpu',type=int,default=0);ap.add_argument('--images',action='store_true');args=ap.parse_args()
cfg=json.loads(pathlib.Path(args.config).read_text())
from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':args.gpu,'physics_gpu':args.gpu,'renderer':'PathTracing'})
from replica_v006_env import Replica,W
import numpy as np,h5py
from scipy.spatial.transform import Rotation
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
(out/'config.json').write_text(json.dumps({'config':cfg,'args':vars(args),'code_sha256':{n:hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest() for n in ['replica_v006_env.py','replica_fast_env.py','replay_task3.py']}},indent=2))
env=Replica(app,cfg);summ=[]
ids=['000021','000023','000032','000033','000040','000044','000046'] if args.episodes=='validation' else args.episodes.split(',')
for eid in ids:
 fpath=next((W/'data/task3-2_vertical_stacking_2').glob('episode_'+eid+'*'))
 with h5py.File(fpath,'r') as f:
  refq=f['observations/qpos'][:];cmd=f[args.source][:];refb=f['sim/block_poses'][:];times=f['sim/time'][:]
  scene_path=W/'reference/closed_loop/scenes'/f'{eid}.json'
  if not scene_path.exists():scene_path=W/'replica/scenes'/f'{eid}.json'
  if not scene_path.exists():raise FileNotFoundError(f'Frozen scene required: {eid}')
  scene=json.loads(scene_path.read_text())
  env.reset(scene);q=[env.state()];b=[env.blocks()];contacts=[];start=time.time()
  n=min(len(times),int(args.seconds*30)+1)
  for i in range(n-1):
   q.append(env.step(cmd[i],float(times[i+1]-times[i])));b.append(env.blocks())
   if env.contact_views:contacts.append(env.contact_forces())
  q=np.asarray(q);b=np.asarray(b);initial=np.array(scene['block_poses']);target=initial[3:6,:2].mean(0);xy=np.linalg.norm(b[-1,6:,:2]-target,axis=1)
  order=np.argsort(b[-1,6:,2]);ze=np.abs(b[-1,6:,2][order]-[.045,.075]);up=Rotation.from_quat(b[-1,6:,3:]).as_matrix()[:,2,2]
  vel=env.bview.get_velocities()[6:,:3];lift=(b[:,6:,2]-initial[6:,2]).max(0)
  err=q-refq[:n];idx=np.r_[0:7,8:15]
  result={'episode':fpath.stem,'completed':n==len(times),'sim_seconds':float(times[n-1]),'wall_s':time.time()-start,'joint_rmse_rad':float(np.sqrt(np.mean(err[:,idx]**2))),'joint_rmse_each':np.sqrt(np.mean(err**2,axis=0)).tolist(),'final_xy_mm':(xy*1000).tolist(),'final_z_mm_sorted':(ze*1000).tolist(),'upright':up.tolist(),'speed_m_s':np.linalg.norm(vel,axis=1).tolist(),'max_lift_mm':(lift*1000).tolist(),'lifted_20mm':(lift>.02).tolist(),'both_stacked':{str(mm):bool((xy<mm/1000).all() and (ze<.01).all() and (up>.94).all() and (np.linalg.norm(vel,axis=1)<.03).all()) for mm in [5,10,15]},'final_block_vs_recording_mm':(np.linalg.norm(b[-1,6:,:3]-refb[n-1,6:,:3],axis=1)*1000).tolist()}
  if contacts:
   cf=np.asarray(contacts);bilateral=(np.linalg.norm(cf,axis=-1)>.01).all(axis=2).any(axis=1);held=bilateral & ((b[1:,6:,2]-initial[6:,2])>.02);streak=np.zeros(2,int);maximum=streak.copy()
   for h in held:streak=np.where(h,streak+1,0);maximum=np.maximum(maximum,streak)
   result['bilateral_lift_max_contiguous_s']=(maximum/30).tolist();result['grasp_success_each']=(maximum>=15).tolist()
  np.savez_compressed(out/f'{eid}.npz',q=q,blocks=b,refq=refq[:n],refblocks=refb[:n],cmd=cmd[:n],t=times[:n],contacts=np.array(contacts));summ.append(result);(out/'summary.json').write_text(json.dumps(summ,indent=2));print('REPLAY_RESULT',json.dumps(result),flush=True)
  if args.images:
   from PIL import Image
   ims=env.images();cams=['left_back_camera','right_front_camera','left_wrist_camera','back_wrist_camera'];canvas=Image.new('RGB',(1280,960))
   for ci,c in enumerate(cams):canvas.paste(Image.fromarray(ims[c]),(ci%2*640,ci//2*480))
   canvas.save(out/f'{eid}_final.png')
app.close()
