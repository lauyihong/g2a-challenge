import argparse,json,pathlib,sys,hashlib
sys.dont_write_bytecode=True
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int);args=ap.parse_args()
R=pathlib.Path('/root/autodl-tmp/tower_sim');sys.path.insert(0,str(R/'v007'))
from boot import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':args.gpu,'multi_gpu':False})
from pxr import Usd,UsdGeom,UsdShade
out={}
for filename in ['station.usdz','aliyun-rtx-training.usdz']:
    p=R/'assets/station'/filename;s=Usd.Stage.Open(str(p));items=[]
    for prim in s.Traverse():
        path=str(prim.GetPath())
        if '/ReplayTaskBlocks/Foundation01' not in path and '/ReplayTaskBlocks/TowerL2_01' not in path:continue
        attrs={}
        for a in prim.GetAttributes():
            v=a.Get()
            if v is None:continue
            t=str(v)
            attrs[a.GetName()]={'type':str(a.GetTypeName()),'value':t if len(t)<2000 else t[:500], 'length':len(t),'sha256':hashlib.sha256(t.encode()).hexdigest()}
        materials=[]
        if prim.IsA(UsdGeom.Mesh):
            mat,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if mat:
                for m in Usd.PrimRange(mat.GetPrim()):
                    materials.append({'path':str(m.GetPath()),'type':m.GetTypeName(),'attrs':{a.GetName():str(a.Get()) for a in m.GetAttributes()},'connections':{a.GetName():[str(c) for c in a.GetConnections()] for a in m.GetAttributes() if a.GetConnections()}})
        items.append({'path':path,'type':prim.GetTypeName(),'attrs':attrs,'materials':materials})
    out[filename]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'meters_per_unit':UsdGeom.GetStageMetersPerUnit(s),'items':items}
dest=R/'scene_inspection_20261019/alignment/asset_inspection.json';dest.write_text(json.dumps(out,indent=2));print('INSPECT_DONE',dest,flush=True)
app.close()
