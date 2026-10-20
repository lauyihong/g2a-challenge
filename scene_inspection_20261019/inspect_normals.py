import argparse,json,pathlib,sys,hashlib
sys.dont_write_bytecode=True
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int);args=ap.parse_args()
R=pathlib.Path('/root/autodl-tmp/tower_sim');sys.path.insert(0,str(R/'v007'));sys.path.insert(0,str(R/'precision_20261019/devset'))
import run_dev_v007 as guard
guard.check_v007()
from boot import SimulationApp
import v007_env as V
kw,_=V.app_settings(V.load_config());kw.update(active_gpu=args.gpu,physics_gpu=args.gpu,multi_gpu=False)
app=SimulationApp(kw)
from pxr import Usd,UsdGeom,UsdShade
import numpy as np,carb
from PIL import Image
s=json.loads((R/'v007/scenes/000001.json').read_text());assert s['split']=='train'
env=V.V007(app,num_envs=1);env.reset([s]);q0=env.qpos().copy();b0=env.blocks().copy()
out=R/'scene_inspection_20261019/alignment/normals_train000001';out.mkdir(exist_ok=False)
st=carb.settings.get_settings();report={'meshes':[],'materials':[]}
meshes=[]
for p in Usd.PrimRange(env.stage.GetPrimAtPath('/World/envs/env_0/Blocks')):
    if p.IsA(UsdGeom.Mesh):
        m=UsdGeom.Mesh(p);n=m.GetNormalsAttr().Get();c=m.GetFaceVertexCountsAttr().Get()
        report['meshes'].append({'path':str(p.GetPath()),'interpolation':m.GetNormalsInterpolation(),'normals_len':len(n),'points_len':len(m.GetPointsAttr().Get()),'faces':len(c),'corners':sum(c),'subdivision':m.GetSubdivisionSchemeAttr().Get()});meshes.append((m,n,m.GetNormalsInterpolation()))
    if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset):
        mat,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        if mat:
            for a in Usd.PrimRange(mat.GetPrim()):
                report['materials'].append({'path':str(a.GetPath()),'attrs':{v.GetName():str(v.Get()) for v in a.GetAttributes()}})
def capture(name):
    ims=env.images();assert np.array_equal(q0,env.qpos()) and np.array_equal(b0,env.blocks())
    for cam in V.CAMERAS:Image.fromarray(V.V007.dataset_view(cam,ims[(0,cam)])).save(out/f'{name}_{cam}.png')
capture('baseline')
for m,n,interp in meshes:
    m.GetNormalsAttr().Set(n);m.SetNormalsInterpolation(interp)
capture('identical_normals_reauthored')
st.set('/rtx/ambientOcclusion/enabled',False);capture('reauthored_ao_off')
report['state_unchanged']=True;guard.check_v007()
(out/'report.json').write_text(json.dumps(report,indent=2));print('NORMALS_DONE',flush=True);app.close()
