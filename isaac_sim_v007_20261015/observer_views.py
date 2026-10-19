"""Render candidate observer viewpoints for the v007 videos (display only; no policy). Saves one JPEG per view.
usage: python observer_views.py --tag NAME [--episode 000046] [--frame 450] [--gpu 0]"""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--episode', default='000046')
ap.add_argument('--frame', type=int, default=450); ap.add_argument('--gpu', type=int, default=0); args = ap.parse_args()
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config()); kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)
import h5py, numpy as np
from PIL import Image
VIEWS = {  # name: (eye mm, target mm) in the env frame (+X left, +Y front, Z up; table x 0..960, y -660..0)
    'top_tilt': ([480, -200, 1300], [300, -420, 40]),
    'front_edge_high': ([550, -20, 950], [300, -400, 40]),
    'right_front_high': ([900, -60, 850], [300, -400, 40]),
    'back_high': ([480, -620, 1050], [300, -380, 40]),
}
out = V.V / 'results' / args.tag; out.mkdir(parents=True, exist_ok=False)
scene = json.loads((V.V / 'scenes' / f'{args.episode}.json').read_text())
cmd = h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scene['source_file'], 'r')['leader/qpos'][:]
env = V.V007(app, num_envs=1)
for n, (eye, tgt) in VIEWS.items():
    env.add_observer(eye, tgt, name=n)
env.reset([scene])
for f in range(args.frame):
    env.step(cmd[f][None])
ims = env.images()
for n in VIEWS:
    Image.fromarray(ims[(0, n)]).save(out / f'{n}.jpg', quality=88)
print('VIEWS_DONE', list(VIEWS), flush=True)
app.close()
