"""Diagnostic only: replay the already-recorded first action chunk; no policy connection."""
import argparse,pathlib,json,hashlib,time
from runtime_options import add_options,app_config,frozen_config,perturbations
ap=argparse.ArgumentParser();add_options(ap);ap.add_argument('--tag',required=True);args=ap.parse_args()
from boot import SimulationApp
app=SimulationApp(app_config(args))
from replica_fast_env import Replica,W
import numpy as np
from PIL import Image
R=W/'replica';source=R/'results/task2_A_210_fast';req=json.loads((source/'requests.json').read_text())
e=Replica(app,frozen_config(),perturbations(args));e.reset(json.loads((W/'reference/closed_loop/scenes/000046.json').read_text()))
out=R/'results'/args.tag;out.mkdir(exist_ok=False);rows=[];qs=[]
for i,frames in enumerate([args.warmup_frames,args.render_frames,12]):
 if i==1:
  for a in req[0]['action_chunk']:e.step(a,.1)
 images=e.images(frames);qs.append(e.state());row=dict(capture=i,state=e.state().tolist(),image_sha256={c:hashlib.sha256(im.tobytes()).hexdigest() for c,im in images.items()})
 if i<2:row['matches_task2']={c:row['image_sha256'][c]==req[i]['image_sha256'][c] for c in images}
 if i==1:prev=images
 if i==2:row['same_pose_extra_capture_mae']={c:float(abs(im.astype(float)-prev[c]).mean()) for c,im in images.items()};row['same_pose_state_max_difference']=float(abs(qs[2]-qs[1]).max())
 for c,im in images.items():Image.fromarray(im).save(out/f'{i}_{c}.png')
 rows.append(row)
(out/'summary.json').write_text(json.dumps(dict(args=vars(args),diagnostic_only=True,policy_requests=0,captures=rows),indent=2));print('RENDER_REPEAT',json.dumps(rows),flush=True)
app.close()
