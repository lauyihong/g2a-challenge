"""NON-OFFICIAL ambient light choice for v007, training split only (pre-registered in PROJECT_LOG.md).

The official key light stays as authored. One untextured DomeLight is added; candidates are common defaults.
Rule: highest mean SSIM (4 cameras x first frames of 8 training demos); ties -> lower MAE.
usage: python light_select.py --tag NAME [--gpu 0]
"""
import argparse, io, json
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--gpu', type=int, default=0); args = ap.parse_args()
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config()); kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)
import h5py, numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

CANDIDATES = {  # name: (intensity, colour)
    'none': (0, (1, 1, 1)),
    'white_400': (400, (1, 1, 1)),          # v005 recipe value (v005 also altered the key light; v007 does not)
    'white_500': (500, (1, 1, 1)),
    'white_1000': (1000, (1, 1, 1)),        # common Kit/Isaac Sim dome default
    'grey075_2000': (2000, (0.75, 0.75, 0.75)),  # Isaac Lab DomeLightCfg example
    'grey075_3000': (3000, (0.75, 0.75, 0.75)),  # Isaac Lab DomeLightCfg example
}
TRAIN = ['000001', '000002', '000003', '000008', '000009', '000011', '000012', '000018']
out = V.V / 'results' / args.tag; out.mkdir(parents=True, exist_ok=False)
scenes = {e: json.loads((V.V / 'scenes' / f'{e}.json').read_text()) for e in TRAIN}
assert all(s['split'] == 'train' for s in scenes.values())
refs = {}
for e in TRAIN:
    with h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scenes[e]['source_file'], 'r') as h:
        refs[e] = {d: np.asarray(Image.open(io.BytesIO(h[f'observations/images/{d}'][0].tobytes())).convert('RGB')) for _, d, _ in V.CAMERAS.values()}
env = V.V007(app, num_envs=4)
res = {}
for name, (inten, col) in CANDIDATES.items():
    env.set_dome(inten, col)
    rows = []
    for b in range(0, len(TRAIN), 4):
        batch = TRAIN[b:b + 4]
        env.reset([scenes[e] for e in batch])
        ims = env.images()
        for i, e in enumerate(batch):
            for cam, (_, d, _) in V.CAMERAS.items():
                sim = V.V007.dataset_view(cam, ims[(i, cam)]); ref = refs[e][d]
                rows.append({'episode': e, 'camera': d, 'ssim': float(structural_similarity(ref, sim, channel_axis=-1, data_range=255)),
                             'mae': float(np.abs(ref.astype(float) - sim).mean())})
            if e == '000001':
                Image.fromarray(np.concatenate([np.concatenate([refs[e][d], V.V007.dataset_view(c, ims[(i, c)])], 1) for c, (_, d, _) in V.CAMERAS.items()], 0)).save(out / f'{name}_{e}.jpg', quality=90)
    res[name] = {'intensity': inten, 'color': col, 'mean_ssim': float(np.mean([r['ssim'] for r in rows])), 'mean_mae': float(np.mean([r['mae'] for r in rows])),
                 'per_camera_ssim': {d: float(np.mean([r['ssim'] for r in rows if r['camera'] == d])) for _, d, _ in V.CAMERAS.values()}, 'rows': rows}
    print('LIGHT', name, json.dumps({k: v for k, v in res[name].items() if k != 'rows'}), flush=True)
best = sorted(res, key=lambda n: (-round(res[n]['mean_ssim'], 4), res[n]['mean_mae']))[0]
(out / 'selection.json').write_text(json.dumps({'rule': __doc__, 'chosen': best, 'results': res}, indent=1))
print('CHOSEN', best, flush=True)
app.close()
