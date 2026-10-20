"""Isolated static rendering ablations; frozen training scene; never used as a policy evaluation."""
import argparse, hashlib, json, pathlib, sys, time
sys.dont_write_bytecode=True
ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int,required=True); ap.add_argument('--episode',default='000001'); ap.add_argument('--tag',default='edges_train000001'); args=ap.parse_args()
ROOT=pathlib.Path('/root/autodl-tmp/tower_sim'); VDIR=ROOT/'v007'; OUT=ROOT/'scene_inspection_20261019/alignment'/args.tag
sys.path.insert(0,str(ROOT/'precision_20261019/devset'))
import run_dev_v007 as guard
guard.check_v007()
scene_path=VDIR/'scenes'/f'{args.episode}.json'
scene=json.loads(scene_path.read_text()); assert scene['split']=='train'
scene_hash=hashlib.sha256(scene_path.read_bytes()).hexdigest()
OUT.mkdir(parents=True,exist_ok=False)
def deny(event,params):
    if event=='open' and params and isinstance(params[0],(str,bytes)):
        p=str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p: raise PermissionError('no_demonstration_access')
sys.addaudithook(deny)
sys.path.insert(0,str(VDIR))
from boot import SimulationApp
import v007_env as V
kw,_=V.app_settings(V.load_config()); kw.update(active_gpu=args.gpu,physics_gpu=args.gpu,multi_gpu=False)
app=SimulationApp(kw)
import numpy as np, carb
from PIL import Image
from pxr import UsdLux
env=V.V007(app,num_envs=1); env.reset([scene]); q0=env.qpos().copy(); b0=env.blocks().copy()
st=carb.settings.get_settings()
keys=['/rtx/rendermode','/rtx/ambientOcclusion/enabled','/rtx/ambientOcclusion/rayLength','/rtx/ambientOcclusion/minSamples','/rtx/ambientOcclusion/maxSamples','/rtx/indirectDiffuse/enabled','/rtx/indirectDiffuse/scalingFactor','/rtx/indirectDiffuse/maxBounces','/rtx/shadows/enabled','/rtx/post/aa/op','/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/optixDenoiser/enabled']
initial={k:st.get(k) for k in keys}
lights=[]
for p in env.stage.Traverse():
    if p.HasAPI(UsdLux.LightAPI):
        lights.append({'path':str(p.GetPath()),'attrs':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith('inputs:')}})
keylight=env.stage.GetPrimAtPath(env.env_paths[0]+'/Station/StationModel/StationLighting/TopWhitePlaneLight')
assert keylight.IsValid()
attrs={k:keylight.GetAttribute('inputs:'+k).Get() for k in ['enableColorTemperature','intensity','color','colorTemperature']}
def restore():
    for k,v in initial.items():
        if v is not None: st.set(k,v)
    for k,v in attrs.items(): keylight.GetAttribute('inputs:'+k).Set(v)
    env.set_dome(500)
def oldlight():
    keylight.GetAttribute('inputs:enableColorTemperature').Set(False)
    keylight.GetAttribute('inputs:intensity').Set(3000.)
    env.set_dome(400)
report={'status':'running','episode':args.episode,'scene_sha256':scene_hash,'physics_steps':0,'policy_called':False,'official_score':False,'v007_pins':guard.PINNED_V007_SHA256,'initial_runtime':initial,'initial_lights':lights,'variants':{}}
def capture(name):
    t=time.time(); images=env.images()
    assert np.array_equal(q0,env.qpos()) and np.array_equal(b0,env.blocks())
    folder=OUT/name; folder.mkdir()
    for cam in V.CAMERAS: Image.fromarray(V.V007.dataset_view(cam,images[(0,cam)])).save(folder/f'{cam}.png')
    report['variants'][name]={'wall_s':time.time()-t,'settings':{k:st.get(k) for k in keys},'keylight':{k:str(keylight.GetAttribute('inputs:'+k).Get()) for k in attrs},'dome':str(env.stage.GetPrimAtPath('/World/NonOfficialDomeLight').GetAttribute('inputs:intensity').Get())}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)); print('CAPTURED',name,flush=True)
capture('baseline')
st.set('/rtx/ambientOcclusion/enabled',False); capture('ao_off')
restore(); capture('ao_restored')
oldlight(); capture('historical_lighting')
st.set('/rtx/ambientOcclusion/enabled',False); capture('historical_lighting_ao_off')
restore(); capture('baseline_restored')
st.set('/rtx/rendermode','PathTracing'); st.set('/rtx/pathtracing/spp',16); st.set('/rtx/pathtracing/totalSpp',64); st.set('/rtx/pathtracing/optixDenoiser/enabled',True); st.set('/rtx/pathtracing/mgpu/enabled',False)
capture('pathtracing_current_lighting')
oldlight(); capture('pathtracing_historical_lighting')
restore()
guard.check_v007(); assert hashlib.sha256(scene_path.read_bytes()).hexdigest()==scene_hash
report.update(status='complete',state_unchanged=True,source_files_unchanged=True)
report['files']={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*.png')}
(OUT/'report.json').write_text(json.dumps(report,indent=2));print('DIAG_COMPLETE',OUT,flush=True)
app.close()
