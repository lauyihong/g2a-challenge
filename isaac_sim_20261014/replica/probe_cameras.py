from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
from replica_env import Replica,W
from pxr import UsdGeom,Gf
import json,numpy as np
from PIL import Image,ImageDraw
e=Replica(app);scene=json.loads((W/'reference/closed_loop/scenes/000046.json').read_text());e.reset(scene)
for p in e.stage.Traverse():
 if 'Light' in p.GetTypeName():print('LIGHT',p.GetPath(),[(a.GetName(),str(a.Get())) for a in p.GetAttributes() if a.HasAuthoredValue()],flush=True)
out=W/'replica/results/camera_probe';out.mkdir(exist_ok=True)
rows={name:[] for name in e.mapping['cameras']}
for near in [.005,.01,.03,.05,.1]:
 for name in rows:e.stage.GetPrimAtPath('/Observation/'+name).GetAttribute('clippingRange').Set(Gf.Vec2f(near,10.))
 for name,im in e.images().items():
  small=Image.fromarray(im).resize((320,240));ImageDraw.Draw(small).text((8,8),str(near),fill='red');rows[name].append(np.array(small))
for name,ims in rows.items():Image.fromarray(np.concatenate(ims,axis=1)).save(out/(name+'.png'))
app.close()
