"""Safety-filter constants from the TRAIN demos (rax-am t5): per-row command step of the arm joints, tool workspace
(FK of the commanded joints), and the official T5 track bounds. Writes src/safety_t5.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
from kin2 import Arm  # noqa: E402

LOW = Path('/nvme2/tower-challenge-data/t45/lowdim_isaaclab_20261024')
TR = Path('/nvme4/tower-challenge-training/deployment/task_t45_20261023/tracks/official')
arms = {0: Arm('left'), 1: Arm('back')}
out = {}
for v in ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3'):
    step, step_first, P = [], [], {0: [], 1: []}
    for f in sorted((LOW / v).glob('*.npz')):
        A = json.loads(f.with_suffix('.json').read_text())
        if A['split'] != 'train':
            continue
        c = np.load(f)['leader__qpos'].astype(np.float64)
        d = np.abs(np.diff(c, axis=0))
        step.append(d[:, list(range(7)) + list(range(8, 15))].max(0))
        for a, cols in ((0, slice(0, 7)), (1, slice(8, 15))):
            P[a].append(np.array([arms[a].fk(q)[0] for q in c[::5, cols]]))
    tr = json.loads((TR / f'official_track_{v[:7]}_30hz.json').read_text())
    S = np.max(step, 0)
    out[v] = dict(max_row_step_rad=S.tolist(),
                  tool_box={str(a): dict(lo=np.concatenate(P[a]).min(0).tolist(), hi=np.concatenate(P[a]).max(0).tolist()) for a in (0, 1)},
                  action_lower=tr['action_lower'], action_upper=tr['action_upper'], track_id=tr.get('id'))
    print(v, np.round(S, 4).tolist(), {a: np.round(out[v]['tool_box'][str(a)]['lo'], 3).tolist() for a in (0, 1)},
          {a: np.round(out[v]['tool_box'][str(a)]['hi'], 3).tolist() for a in (0, 1)})
(HERE.parent / 'src' / 'safety_t5.json').write_text(json.dumps(out, indent=1))
