"""Visual-only normal-map ablation, frozen train initial scene, no physics stepping."""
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
from PIL import Image,ImageDraw
s=json.loads((R/'v007/scenes/000001.json').read_text());assert s['split']=='train'
env=V.V007(app,num_envs=1);env.reset([s]);q0=env.qpos().copy();b0=env.blocks().copy()
out=R/'scene_inspection_20261019/alignment/normalmaps_train000001';out.mkdir(exist_ok=False)
st=carb.settings.get_settings();normal_inputs=[]
for p in Usd.PrimRange(env.stage.GetPrimAtPath('/World/envs/env_0/Blocks')):
    a=p.GetAttribute('inputs:normal')
    if a and a.GetConnections(): normal_inputs.append((a,list(a.GetConnections())))
assert len(normal_inputs)==48,len(normal_inputs)
report={'normal_connections':{str(a.GetPath()):[str(c) for c in cs] for a,cs in normal_inputs},'variants':[]}
images={}
def capture(name):
    ims=env.images();assert np.array_equal(q0,env.qpos()) and np.array_equal(b0,env.blocks())
    for cam in V.CAMERAS:Image.fromarray(V.V007.dataset_view(cam,ims[(0,cam)])).save(out/f'{name}_{cam}.png')
    images[name]=Image.fromarray(V.V007.dataset_view('high',ims[(0,'high')]))
    report['variants'].append(name)
capture('baseline')
for a,cs in normal_inputs:a.SetConnections([])
capture('normalmap_off')
st.set('/rtx/ambientOcclusion/enabled',False);capture('normalmap_off_ao_off')
st.set('/rtx/ambientOcclusion/enabled',True)
for a,cs in normal_inputs:a.SetConnections(cs)
capture('restored')
canvas=Image.new('RGB',(1280,1040),'#101827');d=ImageDraw.Draw(canvas)
for i,(name,im) in enumerate(images.items()):
    x=i%2*640;y=i//2*520;d.text((x+10,y+10),name,fill='white');canvas.paste(im,(x,y+40))
canvas.save(out/'comparison.jpg',quality=95)
guard.check_v007();report.update(state_unchanged=True,physics_steps=0,policy_called=False,frozen_files_unchanged=True)
report['files']={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
(out/'report.json').write_text(json.dumps(report,indent=2));print('NORMALMAP_DONE',flush=True);app.close()
