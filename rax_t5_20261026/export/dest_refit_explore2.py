"""Exploration (development only, TRAIN renders of 5-3): more destination re-fit models at the left arm's approach frame
(after the l2 insertion); truth = mean xy displacement of the l1 channel walls vs the template's frame 0.
usage: python dest_refit_explore2.py KEYFRAME_DIR PROGRAM_DIR"""
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[2])
from perception_t5 import GroupFit  # noqa: E402
STATIC = ('left_back_camera', 'right_front_camera')
V = 'task5-3_tower_insertion_3'
P = json.loads((Path(sys.argv[2]) / 'plan_t5.json').read_text())[V]
tB = np.load(Path(sys.argv[2]) / f'plan_{V}.npz')['blocks']
ids = P['block_ids']
dest = [i for i, b in enumerate(ids) if b.startswith('destination')]
l2 = P['segments'][0]['block_index']
g = tB[0][l2].copy(); g[:] = np.asarray(P['segments'][0]['goal'], float)
T0 = tB[0].copy(); T0[l2] = g          # template destination with l2 inserted at the template's goal
sub = {'sides_all': [i for i in dest if 'side' in ids[i]],
       'sides_all+l2': [i for i in dest if 'side' in ids[i]] + [l2],
       'walls_roof+l2': [i for i in dest if 'side' in ids[i] or 'roof' in ids[i]] + [l2],
       'l1w+l2': [i for i in dest if 'l1_side' in ids[i]] + [l2],
       'roof': [i for i in dest if 'roof' in ids[i]]}
l1w = [i for i in dest if 'l1_side' in ids[i]]
seg = P['segments'][1]
E = {k: [] for k in sub}
for f in sorted((Path(sys.argv[1]) / V).glob('*.npz')):
    z = np.load(f, allow_pickle=True); kf = list(z['key_frames']); A = json.loads(str(z['attrs_json']))
    fr = next(int(round(x['time'] * 30)) for x in A['events_json'] if x.get('block_id') == seg['block_id'] and x.get('event') == 'phase' and x['phase'] == 'approach')
    j = kf.index(fr)
    im = {c: np.asarray(Image.open(io.BytesIO(z['jpeg_' + c][j])).convert('RGB')) for c in STATIC}
    truth = (z['blocks'][j][l1w, :2].astype(float) - tB[0][l1w, :2]).mean(0)
    allb = dest + [l2]
    for k, s in sub.items():
        fit = GroupFit(T0[s], occluders=[T0[i] for i in allb if i not in s])
        d = fit.fit_xy(im, xy_mm=8.0)
        E[k].append([(d['dx'] - truth[0]) * 1000, (d['dy'] - truth[1]) * 1000])
for k, v in E.items():
    v = np.array(v)
    print(k, 'mean', v.mean(0).round(3), 'sd', v.std(0).round(3), 'absmax', np.abs(v).max(0).round(3), flush=True)
