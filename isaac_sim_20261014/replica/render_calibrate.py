from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':1,'renderer':'PathTracing','samples_per_pixel_per_frame':64})
from replica_env import Replica,W
from pxr import UsdLux,UsdGeom,Gf
import json,numpy as np,h5py,io
from PIL import Image
from skimage.metrics import structural_similarity
e=Replica(app);scene=json.loads((W/'reference/closed_loop/scenes/000046.json').read_text());e.reset(scene)
out=W/'replica/results/render_calibration';out.mkdir(exist_ok=True)
with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob(scene['episode']+'*')),'r') as f:
 refs={c:np.asarray(Image.open(io.BytesIO(f['observations/images/'+c][0].tobytes())).convert('RGB')) for c in e.mapping['cameras']}
light=e.stage.GetPrimAtPath('/Station/StationModel/StationLighting/TopWhitePlaneLight')
dome=UsdLux.DomeLight.Define(e.stage,'/ReplicaFill');dome.CreateColorAttr(Gf.Vec3f(1));dome.CreateIntensityAttr(0)
results=[]
for tag,temp,fill,intensity in [('authored',True,0,3000),('white',False,0,3000),('fill100',False,100,3000),('fill300',False,300,3000),('fill500',False,500,3000)]:
 light.GetAttribute('inputs:enableColorTemperature').Set(temp);light.GetAttribute('inputs:intensity').Set(float(intensity));dome.GetIntensityAttr().Set(float(fill))
 rec={'tag':tag,'temperature':temp,'dome_intensity':fill,'key_intensity':intensity,'cameras':{}}
 for name,im in e.images().items():
  ref=refs[name];rec['cameras'][name]={'mae':float(abs(im.astype(float)-ref).mean()),'ssim':float(structural_similarity(ref,im,channel_axis=-1,data_range=255)),'mean':im.mean((0,1)).tolist()}
  Image.fromarray(np.concatenate([ref,im],axis=1)).save(out/f'{tag}_{name}.png')
 results.append(rec);print('RENDER_COMPARE',json.dumps(rec),flush=True)
(out/'summary.json').write_text(json.dumps(results,indent=2));app.close()
