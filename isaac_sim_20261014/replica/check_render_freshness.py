"""Compare requested image to converged render at the SAME frozen physical pose."""
import argparse,json,pathlib,time
from runtime_options import add_options,app_config,frozen_config,perturbations
ap=argparse.ArgumentParser();add_options(ap);ap.add_argument('--tag',required=True);args=ap.parse_args()
from boot import SimulationApp
app=SimulationApp(app_config(args))
from replica_fast_env import Replica,W
import numpy as np,h5py
from PIL import Image
from skimage.metrics import structural_similarity
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
e=Replica(app,frozen_config(),perturbations(args));scene=json.loads((W/'reference/closed_loop/scenes/000046.json').read_text());e.reset(scene);previous=e.images(args.warmup_frames)
rows=[]
with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob('episode_000046*')),'r') as f:
 cmd=f['leader/qpos'][:]
 for n in range(720):
  e.step(cmd[n],1/30)
  if (n+1)%96:continue
  before=e.state();tic=time.perf_counter();got=e.images(args.render_frames);elapsed=time.perf_counter()-tic
  ref=e.images(48);assert np.max(abs(before-e.state()))<1e-7
  row={'sim_s':(n+1)/30,'render_s':elapsed,'cameras':{}}
  for c in got:
   row['cameras'][c]={'mae_to_converged':float(abs(got[c].astype(float)-ref[c]).mean()),'ssim_to_converged':float(structural_similarity(got[c],ref[c],channel_axis=-1,data_range=255)),'mae_to_previous':float(abs(got[c].astype(float)-previous[c]).mean())}
   if n+1==672:Image.fromarray(np.concatenate([got[c],ref[c]],axis=1)).save(out/(c+'.png'))
  rows.append(row);previous=ref
  print('FRESHNESS',json.dumps(row),flush=True)
(out/'summary.json').write_text(json.dumps(rows,indent=2));app.close()
