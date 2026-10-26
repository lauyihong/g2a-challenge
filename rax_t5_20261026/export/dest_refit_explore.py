"""Exploration (development only, TRAIN demo renders of 5-3): re-fitting the destination before the second insertion.
At the left arm's approach frame (after the l2 insertion), fit (a) walls + roof rigid (translation), (b) the l1 channel
walls only (destination_l1_side_+-1; everything else of the destination, incl. the inserted l2 at its recorded pose, as
occluder), against the truth = mean xy displacement of the l1 walls vs the template's frame 0. Also reports how much the
l1 walls moved during the demo's own l2 insertion. usage: python dest_refit_explore.py KEYFRAME_DIR PROGRAM_DIR OUT_JSON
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
V = 'task5-3_tower_insertion_3'


def main(kdir, prog, outp):
    P = json.loads((Path(prog) / 'plan_t5.json').read_text())[V]
    tB = np.load(Path(prog) / f'plan_{V}.npz')['blocks']
    ids = P['block_ids']
    dest = [i for i, b in enumerate(ids) if b.startswith('destination')]
    wr = [i for i in dest if 'side' in ids[i] or 'roof' in ids[i]]
    l1w = [i for i in dest if 'l1_side' in ids[i]]
    seg = P['segments'][1]
    l2 = P['segments'][0]['block_index']
    rows = []
    for f in sorted((Path(kdir) / V).glob('*.npz')):
        z = np.load(f, allow_pickle=True)
        kf = list(z['key_frames'])
        A = json.loads(str(z['attrs_json']))
        fr = next(int(round(x['time'] * 30)) for x in A['events_json']
                  if x.get('block_id') == seg['block_id'] and x.get('event') == 'phase' and x['phase'] == 'approach')
        j = kf.index(fr)
        im = {c: np.asarray(Image.open(io.BytesIO(z['jpeg_' + c][j])).convert('RGB')) for c in STATIC}
        Bt = z['blocks'][j].astype(float)
        truth = (Bt[l1w, :2] - tB[0][l1w, :2]).mean(0)
        moved = (Bt[l1w, :2] - z['blocks'][0][l1w, :2].astype(float)).mean(0)
        l2_at_goal = tB[0][l2].copy()
        l2_at_goal[:3] = np.asarray(P['segments'][0]['goal'][:3])
        l2_at_goal[3:] = np.asarray(P['segments'][0]['goal'][3:])
        out = dict(file=f.stem[:14], truth_mm=(truth * 1000).round(3).tolist(), l1_walls_moved_in_demo_mm=(moved * 1000).round(3).tolist())
        fa = GroupFit(tB[0][wr], occluders=[tB[0][i] for i in dest if i not in wr] + [l2_at_goal])
        da = fa.fit_xy(im, xy_mm=8.0)
        out['walls_roof_err_mm'] = [round((da['dx'] - truth[0]) * 1000, 3), round((da['dy'] - truth[1]) * 1000, 3)]
        fb = GroupFit(tB[0][l1w], occluders=[tB[0][i] for i in dest if i not in l1w] + [l2_at_goal])
        db = fb.fit_xy(im, xy_mm=8.0)
        out['l1_walls_err_mm'] = [round((db['dx'] - truth[0]) * 1000, 3), round((db['dy'] - truth[1]) * 1000, 3)]
        out['l1_walls_score'] = round(db['score'], 3)
        rows.append(out)
        print(json.dumps(out), flush=True)
    E = {k: np.array([r[k] for r in rows]) for k in ('walls_roof_err_mm', 'l1_walls_err_mm', 'l1_walls_moved_in_demo_mm')}
    summ = {k: dict(mean=v.mean(0).round(3).tolist(), sd=v.std(0).round(3).tolist(), absmax=np.abs(v).max(0).round(3).tolist()) for k, v in E.items()}
    print('SUMMARY', json.dumps(summ))
    Path(outp).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
