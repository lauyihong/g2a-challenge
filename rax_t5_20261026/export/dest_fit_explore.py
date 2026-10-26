"""Exploration (development only, TRAIN demo renders): which destination-tower model localises best?
Variants: block subsets (all / walls+roof / roof only / walls only), per static camera vs both.
Truth from sim/block_poses (privileged; measurement only). usage: python dest_fit_explore.py KEYFRAME_DIR PROGRAM_DIR OUT_JSON
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, sys.argv[2])
from perception_t5 import GroupFit  # noqa: E402

STATIC = ('left_back_camera', 'right_front_camera')


def main(kdir, prog, outp):
    plan = json.loads((Path(prog) / 'plan_t5.json').read_text())
    res = {}
    for v, P in plan.items():
        tB = np.load(Path(prog) / f'plan_{v}.npz')['blocks']
        ids = P['block_ids']
        dest = [i for i, b in enumerate(ids) if b.startswith('destination')]
        subsets = dict(all=dest, walls_roof=[i for i in dest if 'side' in ids[i] or 'roof' in ids[i]],
                       roof=[i for i in dest if 'roof' in ids[i]], walls=[i for i in dest if 'side' in ids[i]])
        out = {}
        files = sorted((Path(kdir) / v).glob('*.npz'))
        for name, sub in subsets.items():
            occ = [tB[0][i] for i in dest if i not in sub]
            for cams in (STATIC, STATIC[:1], STATIC[1:]):
                fit = GroupFit(tB[0][sub], occluders=occ)
                fit.samples = [s for s in fit.samples if s[0].name in cams]
                E = []
                for f in files:
                    z = np.load(f, allow_pickle=True)
                    im = {c: np.asarray(Image.open(io.BytesIO(z['jpeg_' + c][0])).convert('RGB')) for c in cams}
                    d = fit.fit_xy(im, xy_mm=6.0)
                    tr = (z['blocks'][0][sub, :2].astype(float) - tB[0][sub, :2]).mean(0)
                    E.append([(d['dx'] - tr[0]) * 1000, (d['dy'] - tr[1]) * 1000])
                E = np.array(E)
                key = f'{name}|{"+".join(c[:5] for c in cams)}'
                out[key] = dict(mean=E.mean(0).round(3).tolist(), sd=E.std(0).round(3).tolist(), absmax=np.abs(E).max(0).round(3).tolist())
                print(v[:8], key, json.dumps(out[key]), flush=True)
        res[v] = out
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
