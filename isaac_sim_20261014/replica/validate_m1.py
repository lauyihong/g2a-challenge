import json,io,pathlib,argparse
ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--gpu',type=int,default=1);args=ap.parse_args()
from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':args.gpu,'physics_gpu':args.gpu,'renderer':'PathTracing','samples_per_pixel_per_frame':64})
from replica_env import Replica,W
import numpy as np,h5py
from PIL import Image
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
e=Replica(app);results=[]
for path in sorted((W/'reference/closed_loop/scenes').glob('*.json')):
 scene=json.loads(path.read_text());e.reset(scene);rec={'episode':scene['episode'],'q_max_error':float(np.max(np.abs(e.state()-scene['qpos']))),'cameras':{}}
 ef=e.eef().reshape(2,7)
 with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob(scene['episode']+'*')),'r') as f:
  refef=f['observations/eef'][0].reshape(2,7);rec['eef_position_error_mm']=(np.linalg.norm(ef[:,:3]-refef[:,:3],axis=1)*1000).tolist();rec['eef_rotation_error_deg']=((Rotation.from_quat(ef[:,3:]).inv()*Rotation.from_quat(refef[:,3:])).magnitude()*180/np.pi).tolist()
  for name,im in e.images().items():
   ref=np.asarray(Image.open(io.BytesIO(f['observations/images/'+name][0].tobytes())).convert('RGB'))
   rec['cameras'][name]={'mae':float(abs(im.astype(float)-ref).mean()),'ssim':float(structural_similarity(ref,im,channel_axis=-1,data_range=255))}
   if path.stem=='000046':Image.fromarray(np.concatenate([ref,im],axis=1)).save(out/(name+'.png'))
 results.append(rec);(out/'summary.json').write_text(json.dumps(results,indent=2));print('M1_RESULT',json.dumps(rec),flush=True)
app.close()
