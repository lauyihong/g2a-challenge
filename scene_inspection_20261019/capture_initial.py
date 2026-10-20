"""Render frozen initial scenes only; no policy, demos, dynamics steps or environment edits."""
import argparse
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--gpu', type=int, required=True)
args = ap.parse_args()
ROOT = pathlib.Path('/root/autodl-tmp/tower_sim')
DEV = ROOT / 'precision_20261019/devset'
OUT = ROOT / 'scene_inspection_20261019/results_000046'
sys.path.insert(0, str(DEV))
import run_dev_v007 as guard
guard.check_v007()
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(DEV / 'scenes/MANIFEST.json') == guard.PINNED_MANIFEST_SHA256
paths = [ROOT / 'v007/scenes/000046.json'] + [DEV / f'scenes/dev_000046_{c}.json' for c in ['shifted', 'irregular', 'combined']]
scenes = [json.loads(p.read_text()) for p in paths]
for s in scenes[1:]:
    assert s['dev']['base_scene_sha256'] == digest(paths[0])
    assert s['target_mapping'] == scenes[0]['target_mapping']
    assert s['qpos0'] == scenes[0]['qpos0'] and s['cmd0'] == scenes[0]['cmd0']
    assert s['block_poses0'][:6] == scenes[0]['block_poses0'][:6]
before_hash = {str(p): digest(p) for p in paths}
OUT.mkdir(parents=True, exist_ok=False)
def deny_demo(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p:
            raise PermissionError('demonstration_access_forbidden')
sys.addaudithook(deny_demo)
sys.path.insert(0, str(ROOT / 'v007'))
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config())
kw.update(active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False)
app = SimulationApp(kw)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
env = V.V007(app, num_envs=4)
env.add_observer((900, -60, 850), (300, -400, 40))
env.reset(scenes)
q0, b0 = env.qpos().copy(), env.blocks().copy()
ims = env.images()
assert np.array_equal(q0, env.qpos()) and np.array_equal(b0, env.blocks())
assert float(np.max(np.abs(b0[:, :, :3] - np.array([s['block_poses0'] for s in scenes])[:, :, :3]))) < 1e-6
report = dict(status='complete', purpose='initial_state_visual_inspection', official_score=False,
              sim_time_s=0, physics_steps=0, gpu=args.gpu, policy_called=False,
              scene_sha256=before_hash, v007_sha256=guard.PINNED_V007_SHA256,
              observer=dict(eye_mm=[900,-60,850],target_mm=[300,-400,40],display_only=True),
              image_note='raw official images saved; only low/high are rotated 180 degrees in display images',
              scene_records=[])
font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(font_path,24)
small=ImageFont.truetype(font_path,20)
names=['nominal','shifted','irregular','combined']
labels={'low':'Left-back / static','high':'Right-front / static','left_wrist':'Left wrist','back_wrist':'Back wrist'}
for i, name in enumerate(names):
    folder=OUT/name
    folder.mkdir()
    (folder/'scene.json').write_text(json.dumps(scenes[i],indent=2))
    sheet=Image.new('RGB',(1920,840),'#101827')
    d=ImageDraw.Draw(sheet)
    d.text((24,14),f'000046 | {name.upper()} | initial state t = 0 s',font=font,fill='white')
    for cam in list(V.CAMERAS)+['observer']:
        raw=Image.fromarray(ims[(i,cam)])
        raw.save(folder/f'{cam}_raw.png')
        display=Image.fromarray(V.V007.dataset_view(cam,ims[(i,cam)])) if cam in V.CAMERAS else raw
        display.save(folder/f'{cam}_display.png')
        if cam=='observer':
            sheet.paste(display,(0,80))
            d.text((24,50),'Scene overview (display-only camera)',font=small,fill='#9bd6ff')
        else:
            j=list(V.CAMERAS).index(cam)
            x=960+(j%2)*480
            y=80+(j//2)*380
            d.text((x+12,y-28),labels[cam],font=small,fill='#9bd6ff')
            sheet.paste(display.resize((480,360),Image.Resampling.LANCZOS),(x,y))
    d.text((24,810),'Static views shown upright (180 deg display rotation). Raw images preserved. No policy run.',font=small,fill='#c6d0e0')
    sheet.save(OUT/f'{name}_views.jpg',quality=95)
    report['scene_records'].append(dict(name=name,episode=scenes[i]['episode'],
         sampled=scenes[i].get('dev',{}).get('sampled'),target_mapping=scenes[i]['target_mapping'],
         blocks_at_capture=b0[i].tolist(),q_at_capture=q0[i].tolist()))
guard.check_v007()
assert before_hash == {str(p):digest(p) for p in paths}
report['capture_preserved_physics_state']=True
report['files']={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}
(OUT/'capture_report.json').write_text(json.dumps(report,indent=2))
print('CAPTURE_COMPLETE',OUT,flush=True)
app.close()
