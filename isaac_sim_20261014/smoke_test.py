"""Isaac Sim smoke test on the rented server (2026-10-14). The user accepted the NVIDIA Isaac Sim EULA in chat.

Headless: open the public TOWER station USD, render its four cameras at 640x480 with Replicator annotators,
save PNGs, then run 1 s of physics and report how far every rigid body moved (a stable scene moves ~0).
No task logic, no policy; only checks that rendering and PhysX work on this machine.
"""
import os
import sys
import json
import time
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
W = '/root/autodl-tmp/tower_sim'
t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 640, 'height': 480})
import numpy as np
import omni.usd
import omni.timeline
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdPhysics
from PIL import Image

report = dict(app_start_s=round(time.time() - t0, 1))
ctx = omni.usd.get_context()
ok = ctx.open_stage(f'{W}/assets/station/station.usdz')
for _ in range(20):
    app.update()
stage = ctx.get_stage()
report['stage_opened'] = bool(ok and stage)
report['meters_per_unit'] = UsdGeom.GetStageMetersPerUnit(stage)
report['up_axis'] = str(UsdGeom.GetStageUpAxis(stage))
cams = [str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == 'Camera']
rigid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
arts = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
report.update(cameras=cams, rigid_bodies=len(rigid), articulation_roots=arts)

annotators = []
for c in cams:
    rp = rep.create.render_product(c, (640, 480))
    a = rep.AnnotatorRegistry.get_annotator('rgb')
    a.attach([rp])
    annotators.append((c, a))
t1 = time.time()
for _ in range(3):
    rep.orchestrator.step(rt_subframes=4)
report['render_3_steps_s'] = round(time.time() - t1, 2)
os.makedirs(f'{W}/smoke', exist_ok=True)
means = {}
for c, a in annotators:
    img = np.asarray(a.get_data())
    name = c.split('/')[-1] + ('_' + c.split('/')[4] if 'InstalledRobots' in c else '')
    if img.size:
        Image.fromarray(img[..., :3].astype(np.uint8)).save(f'{W}/smoke/{name}.png')
    means[name] = dict(shape=list(img.shape), mean_rgb=np.round(img[..., :3].reshape(-1, 3).mean(0), 1).tolist() if img.size else None)
report['camera_images'] = means

cache = UsdGeom.XformCache()
before = {str(p.GetPath()): np.array(cache.GetLocalToWorldTransform(p).ExtractTranslation()) for p in rigid}
tl = omni.timeline.get_timeline_interface()
tl.play()
t2 = time.time()
for _ in range(60):
    app.update()
report['physics_60_updates_s'] = round(time.time() - t2, 2)
report['sim_time_s'] = round(tl.get_current_time(), 3)
cache = UsdGeom.XformCache()
moved = {k: float(np.linalg.norm(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(k)).ExtractTranslation()) - v))
         for k, v in before.items()}
report['rigid_body_displacement_max'] = max(moved.values()) if moved else None
report['moved_most'] = sorted(moved.items(), key=lambda kv: -kv[1])[:5]
tl.stop()
report['total_s'] = round(time.time() - t0, 1)
json.dump(report, open(f'{W}/smoke/report.json', 'w'), indent=2)
print('SMOKE_REPORT', json.dumps(report), flush=True)
app.close()
