"""Videos of recorded Task5 closed-loop runs (rax-t5-20261026; AutoDL, Isaac Lab; display only, no physics stepping,
no policy call). For each scene of a result directory written by closed_loop_t5_scenes.py: the recorded 30 Hz state
(joints, block poses) is applied every 30/hz frames and rendered with full_replica cams45 (the station's four official
cameras + a display-only observer), with the scene's lighting case re-applied when it had one. Each frame: the four
cameras (2x2, upright display) | observer, a header (variant, case, scene, policy, time, final result) and a footer
saying what this is. The video stops a few seconds after the program finished (static afterwards) and plays at
hz*speed fps.
usage: render_runs_t5.py --results DIR --scenes all|a,b --tag T --label TEXT [--hz 2] [--updates 8] [--speed 6] [--gpu 1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument('--results', required=True)
ap.add_argument('--scenes', default='all')
ap.add_argument('--tag', required=True)
ap.add_argument('--label', required=True)
ap.add_argument('--hz', type=float, default=2.0)
ap.add_argument('--updates', type=int, default=8)
ap.add_argument('--speed', type=float, default=6.0)
ap.add_argument('--tail-s', type=float, default=6.0)
ap.add_argument('--max-frames', type=int, default=0, help='smoke tests only')
ap.add_argument('--gpu', type=int, default=1)
args = ap.parse_args()
RES = Path(args.results)
VARIANT = RES.name
OUT = HERE.parent / 'videos' / args.tag / VARIANT
OUT.mkdir(parents=True, exist_ok=True)
from isaaclab.app import AppLauncher  # noqa: E402
app = AppLauncher(headless=True, enable_cameras=True, device=f'cuda:{args.gpu}').app
try:
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src')
    sys.path.insert(0, '/root/autodl-tmp/tower_sim/full_replica_20261025')
    sys.path.insert(0, str(HERE))
    import tower_lab
    from tower_lab.env import TowerEnv
    import cams45
    import lighting_t5

    summ = {s['scene']: s for s in json.loads((RES / 'summary.json').read_text())}
    man_p = Path(json.loads((RES / 'run.json').read_text())['args']['scenes'])
    if not man_p.is_absolute():
        man_p = HERE.parent / man_p
    SPLIT = json.loads(man_p.read_text())['split'] if man_p.exists() else 'demo'
    scenes = list(summ) if args.scenes == 'all' else args.scenes.split(',')
    cfg = tower_lab.make_cfg(VARIANT, num_envs=1, colocated=True, terminate_on_success=False, terminate_on_failure=False,
                             episode_length_s=400.0, reset_splits=('train', 'validation'))
    cfg.sim.device = f'cuda:{args.gpu}'
    cfg.sim.render_interval = 10 ** 9
    env = TowerEnv(cfg)
    env.reset()
    ids = torch.arange(1, device=env.device)
    env.reset_to(ids, [summ[scenes[0]]['episode']])
    R = cams45.Renderer(env)
    R.images(updates=64)
    LIGHT = lighting_t5.Lighting(R)
    font_p = next((p for p in ('/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
                   if Path(p).exists()), None)
    F1 = ImageFont.truetype(font_p, 22) if font_p else ImageFont.load_default()
    F2 = ImageFont.truetype(font_p, 16) if font_p else ImageFont.load_default()
    NAMES = {'low': 'left_back_camera', 'high': 'right_front_camera', 'left_wrist': 'left_wrist_camera', 'back_wrist': 'back_wrist_camera'}
    title = VARIANT.replace('_', ' ')
    index = {}
    for sc in scenes:
        s = summ[sc]
        z = np.load(RES / f'{sc}.npz')
        Q, B = z['q'], z['blocks']
        pol = json.loads((RES / f'{sc}_policy.json').read_text()) if (RES / f'{sc}_policy.json').exists() else {}
        done = [r for r in pol.get('records', []) if r.get('step') == 'done']
        end = min(len(Q) - 1, (done[0]['executed_rows'] if done else len(Q) - 1) + int(args.tail_s * 30))
        env.reset_to(ids, [s['episode']])
        light = (s.get('case_record') or {}).get('lighting')
        if light:
            LIGHT.apply({k: light[k] for k in ('intensity', 'kelvin', 'azimuth_deg')}, B[0][:, :2].mean(0) * 1000.0)
        ok = s['success_final']
        ge = '/'.join(f"{g['pos_mm']:.1f}" for g in s['goal_err'])
        res_txt = (f"final: {'SUCCESS' if ok else 'FAIL'}  ({s['ops']}/{s['ops_planned']} inserted, goal err {ge} mm, "
                   f"walls max {s['walls_disp_max_mm']:.1f} mm)")
        case_txt = s['case'] + (f"  (light x{light['intensity']:.2f}, {light['kelvin']:.0f} K, az {light['azimuth_deg']:+.0f} deg)" if light else '')
        w = imageio.get_writer(str(OUT / f'{sc}.mp4'), fps=args.hz * args.speed, codec='libx264', quality=7,
                               macro_block_size=16, ffmpeg_log_level='error')
        t0 = time.time()
        frames = list(range(0, end + 1, int(round(30 / args.hz))))
        if args.max_frames:
            frames = frames[:args.max_frames]
        for k, i in enumerate(frames):
            R.set_state(Q[i], B[i])
            ims = R.images(updates=args.updates)
            canvas = Image.new('RGB', (1920, 816), (16, 16, 16))
            for c, name in enumerate(cams45.CAM_ORDER):
                im = Image.fromarray(cams45.display(name, ims[name])).resize((480, 360))
                ImageDraw.Draw(im).text((6, 4), NAMES[name], fill=(255, 255, 0), font=F2)
                canvas.paste(im, ((c % 2) * 480, 72 + (c // 2) * 360))
            canvas.paste(Image.fromarray(ims['observer']).resize((960, 720)), (960, 72))
            d = ImageDraw.Draw(canvas)
            d.text((12, 6), f"{title}   |   case: {case_txt}   |   scene {sc} ({SPLIT} demo {s['episode'][:14]} initial state)",
                   fill=(255, 255, 255), font=F1)
            d.text((12, 38), f"policy: {args.label}   |   t = {i / 30:6.1f} s   |   {res_txt}",
                   fill=(120, 255, 120) if ok else (255, 140, 120), font=F1)
            d.text((12, 794), 'Local Isaac Lab replica (official config copied, NON-official reconstructed gripper layer; '
                   f'not an official score). Playback {args.speed:g}x.', fill=(170, 170, 170), font=F2)
            w.append_data(np.asarray(canvas))
            if k == len(frames) - 1:
                canvas.save(OUT / f'{sc}_last.jpg', quality=88)
        w.close()
        if light:
            LIGHT.restore()
        index[sc] = dict(case=s['case'], success=ok, frames=len(frames), end_s=end / 30, wall_s=time.time() - t0)
        (OUT / 'index.json').write_text(json.dumps(index, indent=1))
        print('RENDERED', sc, s['case'], ok, len(frames), round(time.time() - t0), flush=True)
    print('END status=finished', flush=True)
except BaseException as exc:  # noqa: BLE001
    import traceback
    print('END status=failed', ''.join(traceback.format_exception(exc))[-2000:], flush=True)
    raise
finally:
    import os
    os._exit(0)
