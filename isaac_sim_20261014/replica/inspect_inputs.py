import os,json,pathlib
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from boot import SimulationApp
app=SimulationApp({'headless':True})
from pxr import Usd,UsdGeom,UsdPhysics
import numpy as np,h5py
W=pathlib.Path('/root/autodl-tmp/tower_sim')
s=Usd.Stage.Open(str(W/'assets/station/station.usdz'));c=UsdGeom.XformCache()
out={'prims':[]}
for p in s.Traverse():
 path=str(p.GetPath())
 if ('StandB' in path and (p.HasAPI(UsdPhysics.RigidBodyAPI) or 'Joint' in p.GetTypeName())) or p.GetTypeName() in ['PhysicsScene','Camera'] or '/ReplayTaskBlocks/' in path and p.HasAPI(UsdPhysics.RigidBodyAPI):
  d={'path':path,'type':p.GetTypeName(),'apis':list(p.GetAppliedSchemas()),'attrs':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValue()},'rels':{r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetRelationships()}}
  if p.IsA(UsdGeom.Xformable): d['world']=np.array(c.GetLocalToWorldTransform(p)).tolist()
  out['prims'].append(d)
fpath=next((W/'data/task3-2_vertical_stacking_2').glob('episode_000046*'))
with h5py.File(fpath,'r') as f:
 out['attrs']={k:str(v) for k,v in f.attrs.items()}
 out['datasets']={}
 def visit(k,v):
  if isinstance(v,h5py.Dataset):
   out['datasets'][k]={'shape':v.shape,'dtype':str(v.dtype)}
   if 'images' not in k and 0<v.size<1000000 and len(v.shape)>0:out['datasets'][k].update(first=np.asarray(v[0]).tolist(),last=np.asarray(v[-1]).tolist())
 f.visititems(visit)
(W/'replica/results/inputs.json').write_text(json.dumps(out,indent=2,default=str))
print('INSPECT_DONE',flush=True)
app.close()
