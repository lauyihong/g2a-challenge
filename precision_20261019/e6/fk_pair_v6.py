"""E6 paired replay: post-hoc DIAGNOSTIC, hand (proxy FK) vs block shift (does not change any precheck verdict).

Inputs (copied from AutoDL e6_replay/results/<tag>/): <ep>.npz (q_orig, q_relab, blocks_*, cmd_orig, dq30) and
decomposition.json (r and dp per block). For each first/second block it reports, at frames r-k (k in OFFSETS):
  hand_shift  = FK(q_relab) - FK(q_orig)              replayed (observed) back gripper centre, world xy, mm
  block_shift = block_relab - block_orig               Isaac block xy, mm
  cmd_shift   = FK(cmd + dq30) - FK(cmd)               the relabelled command itself (should be ~dp near r)
FK = MuJoCo proxy (evaluation/simulation/converted/scene.mjb), back gripper centre = mean of back_gripper_link1/2
origins, exactly as relabel_v6.py. Run with evaluation/simulation/.venv/bin/python (mujoco 3.x).
usage: python fk_pair_v6.py DIAG_DIR [--offsets 0,3,6,15]   -> DIAG_DIR/fk_decomposition.json
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

MJB = Path('/nvme4/tower-challenge-training/evaluation/simulation/converted/scene.mjb')
ap = argparse.ArgumentParser()
ap.add_argument('diag')
ap.add_argument('--offsets', default='0,3,6,15')
args = ap.parse_args()
diag = Path(args.diag)
offs = [int(x) for x in args.offsets.split(',')]

M = mujoco.MjModel.from_binary_path(str(MJB))
D = mujoco.MjData(M)
QADR = [M.jnt_qposadr[M.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
L1, L2 = M.body('back_gripper_link1').id, M.body('back_gripper_link2').id


def hand(q16):
    D.qpos[:] = M.qpos0
    for i, a in enumerate(QADR):
        D.qpos[a] = q16[i if i < 7 else i + 1]
    mujoco.mj_kinematics(M, D)
    return (D.xpos[L1] + D.xpos[L2]) / 2


dec = json.loads((diag / 'decomposition.json').read_text())
rows = []
for row in dec['per_episode']:
    e = row['episode']
    z = np.load(diag / f'{e}.npz')
    qo, qr, bo, br = z['q_orig'], z['q_relab'], z['blocks_orig'].astype(np.float64), z['blocks_relab'].astype(np.float64)
    cmd = z['cmd_orig'].astype(np.float64)
    cmd_r = cmd.copy()
    cmd_r[:, 8:15] += z['dq30']
    out = {'episode': e}
    for order in (1, 2):
        b = row[f'block{order}']
        r, dp = b['r'], np.asarray(b['dp_mm'])
        k = 7 if order == 1 else 6
        assert np.allclose(np.asarray(b['final_shift_mm']), (br[-1, k, :2] - bo[-1, k, :2]) * 1000, atol=1e-6), 'block index'
        per = {}
        for o in offs:
            t = r - o
            hs = (hand(qr[t]) - hand(qo[t]))[:2] * 1000
            bs = (br[t, k, :2] - bo[t, k, :2]) * 1000
            cs = (hand(cmd_r[t]) - hand(cmd[t]))[:2] * 1000
            per[str(o)] = {'hand_shift_mm': hs.tolist(), 'block_shift_mm': bs.tolist(), 'cmd_shift_mm': cs.tolist(),
                           'hand_minus_dp_mm': float(np.linalg.norm(hs - dp)), 'block_minus_hand_mm': float(np.linalg.norm(bs - hs)),
                           'cmd_minus_dp_mm': float(np.linalg.norm(cs - dp)),
                           'block_z_above_final_mm': float((bo[t, k, 2] - bo[-1, k, 2]) * 1000)}
        out[f'block{order}'] = {'r': r, 'dp_mm': dp.tolist(), 'at_r_minus': per}
    rows.append(out)

summ = {}
for order in (1, 2):
    s = {}
    for o in offs:
        g = [r[f'block{order}']['at_r_minus'][str(o)] for r in rows]
        hs = np.array([x['hand_shift_mm'] for x in g])
        dp = np.array([r[f'block{order}']['dp_mm'] for r in rows])
        s[str(o)] = {'median_hand_minus_dp_mm': float(np.median([x['hand_minus_dp_mm'] for x in g])),
                     'mean_hand_minus_dp_vector_mm': (hs - dp).mean(0).tolist(),
                     'median_block_minus_hand_mm': float(np.median([x['block_minus_hand_mm'] for x in g])),
                     'median_cmd_minus_dp_mm': float(np.median([x['cmd_minus_dp_mm'] for x in g])),
                     'median_block_z_above_final_mm': float(np.median([x['block_z_above_final_mm'] for x in g]))}
        if np.abs(dp).sum() > 0:
            s[str(o)]['ls_gain_hand_on_dp'] = float((hs * dp).sum() / (dp * dp).sum())
    summ[f'block{order}'] = s
res = {'tag': dec['tag'], 'null_pair': dec['null_pair'], 'mjb': str(MJB), 'offsets_frames_30hz': offs,
       'note': 'post-hoc diagnostic; verdict is precheck.json of the pair tag', 'summary': summ, 'per_episode': rows}
(diag / 'fk_decomposition.json').write_text(json.dumps(res, indent=1))
print('FK_DECOMPOSITION', json.dumps({'tag': dec['tag'], 'summary': summ}))
