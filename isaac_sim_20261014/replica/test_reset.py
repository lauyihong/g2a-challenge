import os,json,pathlib,time,argparse
ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--tag',default='m1_final_hold_v005');ap.add_argument('--gpu',type=int,default=0);args=ap.parse_args()
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':args.gpu,'physics_gpu':args.gpu,'renderer':'PathTracing','anti_aliasing':2,'samples_per_pixel_per_frame':64})
from replica_env import Replica,W
import numpy as np,h5py,io
from PIL import Image
from skimage.metrics import structural_similarity
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
env=Replica(app,json.loads(pathlib.Path(args.config).read_text()));scene=json.loads((W/'reference/closed_loop/scenes/000046.json').read_text());env.reset(scene)
r={'reset_q':env.state().tolist(),'reset_blocks':env.blocks().tolist(),'eef':env.eef().tolist()}
with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob(scene['episode']+'*')),'r') as f:
 r['recorded_eef']=f['observations/eef'][0].tolist()
 for name,im in env.images().items():
  ref=np.asarray(Image.open(io.BytesIO(f['observations/images/'+name][0].tobytes())).convert('RGB'))
  Image.fromarray(np.concatenate([ref,im],axis=1)).save(out/(name+'.png'))
  r[name]={'mean':im.mean((0,1)).tolist(),'mae':float(abs(im.astype(float)-ref).mean()),'ssim':float(structural_similarity(ref,im,channel_axis=-1,data_range=255))}
 q0=env.state();q=[]
 for i in range(120):q.append(env.step(scene['qpos']).tolist())
 r['hold_4s_max_abs_q_delta']=np.max(abs(np.array(q)-q0),axis=0).tolist();r['hold_final_q']=env.state().tolist();r['hold_final_blocks']=env.blocks().tolist()
 r['hold_last_second_max_abs_q_change']=np.max(abs(np.diff(np.array(q)[-30:],axis=0)),axis=0).tolist()
(out/'report.json').write_text(json.dumps(r,indent=2));print('RESULT',json.dumps(r),flush=True)
app.close()
