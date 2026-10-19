"""Save one v007 capture of a scene at chosen times next to the demo frames (render debugging; no policy)."""
import argparse, io, json
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--episode', default='000046')
ap.add_argument('--frames', default='0,300'); ap.add_argument('--gpu', type=int, default=0); args = ap.parse_args()
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config()); kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)
import h5py, numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
out = V.V / 'results' / args.tag; out.mkdir(parents=True, exist_ok=False)
scene = json.loads((V.V / 'scenes' / f'{args.episode}.json').read_text())
h = h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scene['source_file'], 'r'); cmd = h['leader/qpos'][:]
env = V.V007(app, num_envs=1); env.reset([scene])
want = sorted(int(x) for x in args.frames.split(',')); fr = 0; res = {}
for target in want:
    while fr < target:
        env.step(cmd[fr][None]); fr += 1
    from pxr import UsdGeom
    xc = UsdGeom.XformCache(); usd_b7 = list(xc.GetLocalToWorldTransform(env.stage.GetPrimAtPath('/World/envs/env_0/Blocks/block7')).ExtractTranslation())
    print('STATE', fr, 'q_err', float(np.abs(env.qpos()[0] - h['observations/qpos'][fr]).max()), 'phys_b7_mm', (env.blocks()[0, 7, :3] * 1000).round(1).tolist(), 'usd_b7', [round(v, 1) for v in usd_b7], flush=True)
    ims = env.images(); tiles = []; res[fr] = {}
    for name, (_, dname, _) in V.CAMERAS.items():
        sim = V.V007.dataset_view(name, ims[(0, name)])
        ref = np.asarray(Image.open(io.BytesIO(h[f'observations/images/{dname}'][fr].tobytes())).convert('RGB'))
        res[fr][dname] = {'ssim': float(structural_similarity(ref, sim, channel_axis=-1, data_range=255)), 'mae': float(np.abs(ref.astype(float) - sim).mean())}
        tiles.append(np.concatenate([ref, sim], 1))
    Image.fromarray(np.concatenate(tiles, 0)).save(out / f'{args.episode}_f{fr:05d}.jpg', quality=90)
    print('VIEW', fr, json.dumps(res[fr]), flush=True)
(out / 'view.json').write_text(json.dumps(res, indent=1))
app.close()
