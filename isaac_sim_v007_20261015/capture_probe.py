"""Capture freshness probe for v007 (no policy, expert commands only).

After 5 s of motion, capture with k app frames and compare against a long capture (k=24) of the same frozen state.
A capture is fresh when it equals the long capture up to the renderer's own frame-to-frame noise (two long captures).
usage: python capture_probe.py --tag NAME [--episode 000046] [--gpu 0]
"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--episode', default='000046')
ap.add_argument('--gpu', type=int, default=0)
args = ap.parse_args()

from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config())
kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)

import h5py
import numpy as np

out = V.V / 'results' / args.tag
out.mkdir(parents=True, exist_ok=False)
scene = json.loads((V.V / 'scenes' / f'{args.episode}.json').read_text())
cmd = h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scene['source_file'], 'r')['leader/qpos'][:]
env = V.V007(app, num_envs=1)
env.reset([scene])


def mae(a, b):
    return {n: float(np.abs(a[(0, n)].astype(float) - b[(0, n)]).mean()) for n in V.CAMERAS}


rep = {}
t0 = time.time()
env.images(updates=64)
rep['first_capture_s'] = time.time() - t0
frame = 0
rep['k'] = {}
for k in [4, 8, 16, 24, 32, 48]:
    for _ in range(150):
        env.step(cmd[frame][None])
        frame += 1
    t0 = time.time()
    a = env.images(updates=k)
    dt = time.time() - t0
    b = env.images(updates=128)
    c = env.images(updates=128)
    rep['k'][k] = {'capture_s': dt, 'mae_vs_long': mae(a, b), 'noise_long_vs_long': mae(b, c), 'frame': frame}
    print('PROBE', k, json.dumps(rep['k'][k]), flush=True)
(out / 'probe.json').write_text(json.dumps(rep, indent=1))
app.close()
