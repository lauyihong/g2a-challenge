"""Development diagnosis of one recorded replica episode (privileged block poses; analysis only, never seen by the
policy). usage: diag_run_t5.py RESULT_VARIANT_DIR SCENE"""
import json
import sys
from pathlib import Path

import numpy as np

d, sc = Path(sys.argv[1]), sys.argv[2]
S = [x for x in json.loads((d / 'summary.json').read_text()) if x['scene'] == sc][0]
print('success', S['success_final'], 'goal_err', [(g['block_id'], round(g['pos_mm'], 2), round(g['ang_deg'], 2)) for g in S['goal_err']],
      'walls_disp_max_mm', round(S['walls_disp_max_mm'] or 0, 2))
p = json.loads((d / f'{sc}_policy.json').read_text())
print('result', p.get('result'), 'error', (p.get('error') or '')[-600:], 'hold_requests', p.get('hold_requests'))
for r in p.get('records', []):
    st = r.get('step')
    if st in ('perceive_dest', 'perceive_source', 'perceive_dest_sides', 'safety_hold'):
        print(' ', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('t_wall',)})
    if st in ('done', 'stopped'):
        print(' ', st, 'holds', r.get('holds'), 'watchdog', r.get('watchdog'))
        for s in r.get('switches', []):
            print('    switch', s)
z = np.load(d / f'{sc}.npz')
B, q, cmd = z['blocks'], z['q'], z['cmd']
mv = np.linalg.norm(B[-1, :, :3] - B[0, :, :3], axis=1) * 1000
print('blocks moved > 1 mm:', {i: round(float(m), 1) for i, m in enumerate(mv) if m > 1})
for t in range(0, len(q), 150):
    zz = {i: round(float(B[t, i, 2] - B[0, i, 2]) * 1000, 1) for i in range(B.shape[1]) if abs(B[t, i, 2] - B[0, i, 2]) > 0.002}
    print(t, 'w_obs', np.round(q[t, [7, 15]], 4).tolist(), 'w_cmd', np.round(cmd[min(t, len(cmd) - 1), [7, 15]], 4).tolist(), 'dz_mm', zz)
