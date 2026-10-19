import argparse,json,pathlib,time
ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--tag',required=True);ap.add_argument('--seconds',type=float,default=70);ap.add_argument('--gpu',type=int,default=0);args=ap.parse_args()
from boot import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=args.gpu,physics_gpu=args.gpu,disable_viewport_updates=True))
from replica_v006_env import Replica,W
import numpy as np,h5py
cfg=json.loads(pathlib.Path(args.config).read_text());e=Replica(app,cfg)
scene=json.loads((W/'replica/scenes/000001.json').read_text());e.reset(scene)
with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob('episode_000001*')),'r') as f:u=f['leader/qpos'][0]
q=[e.state()];start=time.perf_counter()
for i in range(round(args.seconds*30)):q.append(e.step(u,1/30))
q=np.array(q);t=np.arange(len(q))/30;mask=t>5
fit=np.polynomial.polynomial.polyfit(t[mask],q[mask,:7]-u[:7],1)
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
np.savez_compressed(out/'hold.npz',q=q,t=t,u=u)
result=dict(config=cfg,args=vars(args),intercept=fit[0].tolist(),slope=fit[1].tolist(),wall_s=time.perf_counter()-start)
(out/'summary.json').write_text(json.dumps(result,indent=2));print('HOLD',json.dumps(result),flush=True)
app.close()
