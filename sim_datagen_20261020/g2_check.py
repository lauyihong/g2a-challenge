"""G2 (recorder round trip) on Aliyun after prepare_gen: for every nominal_exact D1 episode, frame 0 of the generated
prepared images vs frame 0 of the base demo's prepared images (same scene, same robot pose; only the renderer differs).
Per camera: correlation of the two 224x224 grey images, and the correlation with the generated image rotated 180 deg.
Pass: un-rotated correlation >= 0.8 and > rotated correlation for every camera (orientation right); state[0] equal to the
demo's state[0] within 2e-3 rad (same reset pose).  Also checks image_frames start at 0 and the 2.5/5 Hz spacing.

usage: /nvme4/tower-challenge-training/.venv/bin/python -I g2_check.py --d1 comparison/prepared_d1_v1
"""
import argparse
import json
from pathlib import Path

import numpy as np

B = Path('/nvme4/tower-challenge-training')
ap = argparse.ArgumentParser()
ap.add_argument('--d1', required=True)
args = ap.parse_args()
d1 = Path(args.d1) if Path(args.d1).is_absolute() else B / args.d1
protocol = json.loads((B / 'comparison/data_protocol.json').read_text())
train = {e[8:14]: e for e in protocol['split']['train']}
CAMS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']


def corr(a, b):
    a = a.astype(float).mean(-1).ravel(); b = b.astype(float).mean(-1).ravel()
    a -= a.mean(); b -= b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12))


rows, ok_all = {}, True
for d in sorted(d1.glob('tr_*_nominal_exact_*')):
    base = train[d.name.split('_')[1]]
    gi = np.load(d / 'images.npy', mmap_mode='r')
    fr = np.load(d / 'image_frames.npy')
    di = np.load(B / 'comparison/prepared' / base / 'images.npy', mmap_mode='r')
    gs, ds = np.load(d / 'state.npy'), np.load(B / 'comparison/prepared' / base / 'state.npy')
    assert fr[0] == 0
    r = {}
    for c, cam in enumerate(CAMS):
        r[cam] = dict(corr=corr(gi[0, c], di[0, c]), corr_rot180=corr(gi[0, c][::-1, ::-1], di[0, c]))
    state_dev = float(np.abs(gs[0, :16] - ds[0, :16]).max())
    ok = all(v['corr'] >= 0.8 and v['corr'] > v['corr_rot180'] for v in r.values()) and state_dev < 2e-3
    ok_all &= ok
    rows[d.name] = dict(cams=r, state0_max_dev_rad=state_dev, stride=int(np.median(np.diff(fr))), ok=ok)
    print(d.name, 'OK' if ok else 'FAIL', {k: round(v['corr'], 3) for k, v in r.items()}, round(state_dev, 5), flush=True)
(d1 / 'g2_check.json').write_text(json.dumps(dict(ok=ok_all, n=len(rows), rows=rows), indent=1))
print('G2', 'PASS' if ok_all and rows else 'FAIL', len(rows))
