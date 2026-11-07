"""Development diagnosis: commanded / measured tool point (FK) of the working arm in the target block's frame over an
episode window, vs the same in the scene's own (validation) demo at its close frame. Analysis only (privileged poses).
usage: diag_grasp_t5.py RESULT_VARIANT_DIR SCENE BUNDLE ROW0 ROW1 [STEP]"""
import json
import sys
from pathlib import Path

import numpy as np

d, sc, bundle = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
r0, r1 = int(sys.argv[4]), int(sys.argv[5])
step = int(sys.argv[6]) if len(sys.argv) > 6 else 10
sys.path.insert(0, str(bundle))
from kin2 import Arm, quat_xyzw_to_mat  # noqa: E402

V = d.name
S = [x for x in json.loads((d / 'summary.json').read_text()) if x['scene'] == sc][0]
L = Path('/root/autodl-tmp/isaaclab_tower/data/lowdim_t45') / V / f"{S['episode']}.npz"
A = json.loads(L.with_suffix('.json').read_text())['sim_attrs']
tm = json.loads(A['target_mapping']) if isinstance(A['target_mapping'], str) else A['target_mapping']
ev = json.loads(A['events_json']) if isinstance(A['events_json'], str) else A['events_json']
zd = np.load(L)
k = 0
bi, arm_i = tm[k]['block_index'], tm[k]['arm']
arm = Arm('left' if arm_i == 0 else 'back')
cols = slice(0, 7) if arm_i == 0 else slice(8, 15)
gc = 7 if arm_i == 0 else 15
fc = [int(round(e['time'] * 30)) for e in ev if e.get('block_id') == tm[k]['block_id'] and e.get('event') == 'phase' and e['phase'] == 'close'][0]


def rel(cmdrow, blk):
    p, _ = arm.fk(cmdrow[cols])
    R = quat_xyzw_to_mat(blk[3:])
    return R.T @ (p - blk[:3]) * 1000


Bd, Cd, Qd = zd['sim__block_poses'], zd['leader__qpos'], zd['observations__qpos']
print('demo close frame', fc, 'cmd tool in block frame mm', np.round(rel(Cd[fc], Bd[fc, bi]), 2).tolist(),
      'obs', np.round(rel(Qd[fc], Bd[fc, bi]), 2).tolist(), 'demo width cmd/obs', round(float(Cd[fc + 40, gc]), 4), round(float(Qd[fc + 40, gc]), 4))
z = np.load(d / f'{sc}.npz')
B, q, cmd = z['blocks'], z['q'], z['cmd']
for t in range(r0, min(r1, len(cmd)), step):
    print(t, 'cmd', np.round(rel(cmd[t], B[t, bi]), 2).tolist(), 'obs', np.round(rel(q[t], B[t, bi]), 2).tolist(),
          'w cmd/obs', round(float(cmd[t, gc]), 4), round(float(q[t, gc]), 4))
